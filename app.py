import os, pathlib, sys
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, session, abort
)
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from dotenv import load_dotenv

from flask_login import (
    LoginManager, login_user, login_required,
    logout_user, current_user, UserMixin
)

from authlib.integrations.flask_client import OAuth
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from sqlalchemy import or_
from sqlalchemy.orm import joinedload

from chart_converter import convert_detections_to_text, load_symbol_map

import cv2
import numpy as np
import torch

# --- Windows fix for Linux-saved checkpoints ---
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

# ---------------- Env & Config ----------------
load_dotenv()
basedir = os.path.abspath(os.path.dirname(__file__))

SYM_MAP = load_symbol_map(os.path.join(basedir, "symbol_map.json"))

DATABASE_URL = f"sqlite:///{os.path.join(basedir, 'app.db')}"
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")

UPLOAD_FOLDER = os.path.join(basedir, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URL
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SECRET_KEY"] = SECRET_KEY
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

db = SQLAlchemy(app)
migrate = Migrate(app, db)

# ---------------- Login manager & OAuth ----------------
login_manager = LoginManager(app)
login_manager.login_view = "login"

import sqlite3

def get_db_connection():
    conn = sqlite3.connect("app.db")
    conn.row_factory = sqlite3.Row
    return conn


# ---------------- Guest helper ----------------
def is_guest() -> bool:
    return (not current_user.is_authenticated) and session.get("guest") is True

@app.route("/guest")
def guest():
    session["guest"] = True
    flash("Continuing as guest 🌸 (Forum posting disabled)", "success")
    return redirect(url_for("patterntranslator"))

# ===================== DATABASE MODELS =====================

class User(UserMixin, db.Model):
    __tablename__ = "User"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255))
    name = db.Column(db.String(255))
    role = db.Column(db.String(20), nullable=False, default="user")
    provider = db.Column(db.String(20), nullable=False, default="local")
    profile_pic = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return self.password_hash and check_password_hash(self.password_hash, password)


class Image_Input(db.Model):
    __tablename__ = "Image_Input"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("User.id"))
    filename = db.Column(db.String(255))
    ai_pattern = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    user = db.relationship("User", backref="image_inputs")


class Categories(db.Model):
    __tablename__ = "Categories"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)
    description = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


class Forum_Posts(db.Model):
    __tablename__ = "Forum_Posts"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("User.id"), nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey("Categories.id"))
    title = db.Column(db.Text, nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    user = db.relationship("User", backref="forum_posts")
    category = db.relationship("Categories", backref="posts")


class Tutorials(db.Model):
    __tablename__ = "Tutorials"

    id = db.Column(db.Integer, primary_key=True)
    category_id = db.Column(db.Integer, db.ForeignKey("Categories.id"))
    title = db.Column(db.Text, nullable=False)
    level = db.Column(db.String(50))
    tags = db.Column(db.Text)
    youtube_url = db.Column(db.Text, nullable=False)
    created_by = db.Column(db.Integer, db.ForeignKey("User.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    category = db.relationship("Categories", backref="tutorials")
    creator = db.relationship("User", backref="tutorials_created")

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ---------------- Admin decorator ----------------
def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            return login_manager.unauthorized()
        if current_user.role != "admin":
            abort(403)
        return view_func(*args, **kwargs)
    return wrapped

# ---------------- YOLOv5 (local) ----------------
sys.path.append(os.path.join(os.path.dirname(__file__), "yolov5"))
from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes, check_img_size
from utils.torch_utils import time_sync

device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_model_stride = None
_model_names = None
_imgsz = 960
_conf_thres = 0.15
_iou_thres = 0.30

def _resolve_model_path():
    base = os.path.dirname(__file__)
    weights = os.path.join(base, "best.pt")
    print("Using YOLO weights at:", weights)
    return weights

def get_model():
    global _model, _model_stride, _model_names, _imgsz
    if _model is None:
        weights = _resolve_model_path()
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"YOLO weights not found. Expected at '{weights}'. Place best.pt in project root."
            )
        _model = DetectMultiBackend(weights, device=device)
        _model_stride = int(_model.stride)
        _model_names = _model.names
        _imgsz = check_img_size(_imgsz, s=_model_stride)
    return _model

def run_inference_bboxes(img_bgr: np.ndarray):
    if img_bgr is None:
        raise ValueError("Image decode failed (img_bgr is None).")

    model = get_model()
    names = _model_names

    img0 = img_bgr.copy()
    img = letterbox(img0, _imgsz, stride=_model_stride, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)

    im = torch.from_numpy(img).to(model.device)
    im = im.float() / 255.0
    if im.ndimension() == 3:
        im = im.unsqueeze(0)

    _ = time_sync()
    pred = model(im)

    det = non_max_suppression(
        pred, _conf_thres, _iou_thres,
        classes=None, agnostic=False, max_det=600
    )[0]

    detections = []
    if len(det):
        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], img0.shape).round()
        for *xyxy, conf, cls in det.tolist():
            x1, y1, x2, y2 = map(float, xyxy)
            c = int(cls)

            if isinstance(names, dict):
                name = names.get(c, str(c))
            elif isinstance(names, (list, tuple)) and 0 <= c < len(names):
                name = names[c]
            else:
                name = str(c)

            detections.append({
                "cls": c,
                "name": name,
                "conf": float(conf),
                "box": [x1, y1, x2, y2],
            })
    return detections

def draw_detections(img_bgr: np.ndarray, detections: list) -> np.ndarray:
    """
    Draw YOLO bounding boxes + labels onto the image.
    Returns a NEW annotated image (BGR).
    """
    if img_bgr is None:
        raise ValueError("img_bgr is None")

    annotated = img_bgr.copy()

    for d in detections or []:
        box = d.get("box", None)
        name = d.get("name", "obj")
        conf = d.get("conf", 0.0)

        if not box or len(box) != 4:
            continue

        x1, y1, x2, y2 = [int(round(v)) for v in box]

        # box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), 2)

        # label
        label = f"{name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)

        # label background (white)
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(
            annotated,
            (x1, y_top),
            (x1 + tw + 10, y_top + th + baseline + 6),
            (255, 255, 255),
            -1
        )

        # label text (black)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )

    return annotated



# ---------------- OpenAI translator (optional) ----------------
try:
    from ai_translator import gpt_translate_pattern
except Exception as e:
    def gpt_translate_pattern(*args, **kwargs):
        return f"[AI translator unavailable] {e}"


# ---------------- Create tables ----------------
with app.app_context():
    db.create_all()

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("homepage"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").lower().strip()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Email and password are required.", "error")
            return redirect(url_for("signup"))

        if User.query.filter_by(email=email).first():
            flash("This email is already registered. Please log in.", "error")
            return redirect(url_for("login"))

        u = User(
            email=email,
            name=name or email.split("@")[0],
            role="user",
            provider="local",
        )
        u.set_password(password)
        db.session.add(u)
        db.session.commit()

        session.pop("guest", None)
        login_user(u)
        flash("Account created ✅", "success")
        return redirect(url_for("homepage"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        # role-based redirect
        if current_user.role == "admin":
            return redirect(url_for("admin_profile"))
        return redirect(url_for("profile"))

    if request.method == "POST":
        email = request.form.get("email", "").lower().strip()
        password = request.form.get("password", "")

        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))

        session.pop("guest", None)
        login_user(user)
        flash(f"Welcome back, {user.name or 'crocheter'} 🧵", "success")

        if user.role == "admin":
            return redirect(url_for("admin_profile"))
        return redirect(url_for("profile"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    if current_user.is_authenticated:
        logout_user()
    session.pop("guest", None)
    flash("Logged out ✅", "success")
    return redirect(url_for("homepage"))

# ======================= USER AREA =========================

# ======================= USER ROUTES =========================

@app.route("/")
def homepage():
    return render_template("homepage.html")

@app.route("/translator")
def patterntranslator():
    latest = []
    if current_user.is_authenticated:
        latest = (
            Image_Input.query
            .filter_by(user_id=current_user.id)
            .order_by(Image_Input.created_at.desc())
            .limit(5)
            .all()
        )

    return render_template(
        "patterntranslator.html",
        latest=latest,
        ai_pattern=session.get("last_ai_pattern"),
        original_img=session.get("last_original_img"),
        annotated_img=session.get("last_annotated_img"),
    )


import time  # add at top of file if not already

def draw_detections(img_bgr: np.ndarray, detections: list):
    """Draw YOLO boxes + labels on the image and return annotated BGR image."""
    out = img_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d["box"])
        name = d.get("name", "obj")
        conf = d.get("conf", 0.0)

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        label = f"{name} {conf:.2f}"
        cv2.putText(out, label, (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 2, cv2.LINE_AA)
    return out


@app.post("/detect")
def detect():
    file = request.files.get("image")
    if not file or file.filename == "":
        flash("No image uploaded.", "error")
        return redirect(url_for("patterntranslator"))

    data = file.read()
    img_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        flash("Could not decode image. Please upload PNG/JPG/JPEG/WEBP.", "error")
        return redirect(url_for("patterntranslator"))

    try:
        detections = run_inference_bboxes(img_bgr)
        annotated_bgr = draw_detections(img_bgr, detections)
        ai_text = gpt_translate_pattern(detections)
    except Exception as e:
        flash(f"Detection error: {e}", "error")
        return redirect(url_for("patterntranslator"))

    # ✅ file key (no DB change)
    base_key = f"trans_{int(datetime.utcnow().timestamp())}_{current_user.id if current_user.is_authenticated else 'guest'}"

    # ✅ save images to static/uploads
    original_rel = f"uploads/{base_key}_original.png"
    annotated_rel = f"uploads/{base_key}_annotated.png"

    original_abs = os.path.join(app.config["UPLOAD_FOLDER"], f"{base_key}_original.png")
    annotated_abs = os.path.join(app.config["UPLOAD_FOLDER"], f"{base_key}_annotated.png")

    cv2.imwrite(original_abs, img_bgr)
    cv2.imwrite(annotated_abs, annotated_bgr)

    # ✅ show immediately on translator page (session)
    session["last_ai_pattern"] = ai_text
    session["last_original_img"] = original_rel
    session["last_annotated_img"] = annotated_rel

    # ✅ save to DB for logged-in user
    if current_user.is_authenticated and not is_guest():
        try:
            db.session.add(Image_Input(
                user_id=current_user.id,
                filename=base_key,     # store the base_key (NOT raw filename)
                ai_pattern=ai_text
            ))
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            flash(f"DB save error: {e}", "error")

    flash("Pattern generated ✅", "success")
    return redirect(url_for("patterntranslator"))


from sqlalchemy import case

@app.route("/forum", methods=["GET"])
@login_required
def forum():
    q = request.args.get("q", "").strip()
    cat = request.args.get("cat", "").strip()

    # ✅ categories list for dropdown (put No Category / Uncategorized at top)
    categories = (
        Categories.query
        .order_by(
            case(
                (Categories.name == "No Category", 0),
                (Categories.name == "Uncategorized", 0),
                else_=1
            ),
            Categories.name.asc()
        )
        .all()
    )

    posts_q = (
        Forum_Posts.query
        .options(joinedload(Forum_Posts.user), joinedload(Forum_Posts.category))
        .order_by(Forum_Posts.created_at.desc())
    )

    # ✅ filter by category_id
    if cat.isdigit():
        posts_q = posts_q.filter(Forum_Posts.category_id == int(cat))

    # ✅ search by title/content/author
    if q:
        like = f"%{q}%"
        posts_q = (
            posts_q.join(User)
            .filter(or_(
                Forum_Posts.title.ilike(like),
                Forum_Posts.content.ilike(like),
                User.name.ilike(like),
                User.email.ilike(like),
            ))
        )

    posts = posts_q.all()

    return render_template(
        "forum.html",
        posts=posts,
        categories=categories,  # ✅ IMPORTANT
        q=q,
        cat=cat
    )


@app.route("/forum/new", methods=["POST"])
@login_required
def forum_new():
    title = request.form.get("title", "").strip()
    content = request.form.get("content", "").strip()
    category_id = request.form.get("category_id", "").strip()

    if not title or not content:
        flash("Title and content are required.", "error")
        return redirect(url_for("forum"))

    db.session.add(Forum_Posts(
        user_id=current_user.id,
        category_id=int(category_id) if category_id.isdigit() else None,
        title=title,
        content=content
    ))
    db.session.commit()

    flash("Post created successfully!", "success")
    return redirect(url_for("forum"))


@app.route("/profile")
@login_required
def profile():
    translations = (
        Image_Input.query
        .filter_by(user_id=current_user.id)
        .order_by(Image_Input.created_at.desc())
        .limit(20)
        .all()
    )

    posts = (
        Forum_Posts.query
        .filter_by(user_id=current_user.id)
        .order_by(Forum_Posts.created_at.desc())
        .limit(10)
        .all()
    )

    return render_template(
        "profile.html",
        user=current_user,
        translations=translations,
        posts=posts
    )

@app.post("/forum/post/<int:post_id>/reply")
@login_required
def forum_reply(post_id):
    post = Forum_Posts.query.get_or_404(post_id)

    reply = request.form.get("reply", "").strip()
    if not reply:
        flash("Reply cannot be empty.", "error")
        return redirect(url_for("forum"))

    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    username = current_user.name or "User"

    post.content += (
        "\n\n---\n"
        f"REPLY ({timestamp})\n"
        f"{username}:\n"
        f"{reply}\n"
        "---"
    )

    db.session.commit()
    flash("Reply posted ✅", "success")
    return redirect(url_for("forum"))



@app.post("/forum/post/<int:post_id>/delete")
@login_required
def forum_delete(post_id):
    post = Forum_Posts.query.filter_by(
        id=post_id,
        user_id=current_user.id
    ).first()

    if not post:
        flash("Post not found.", "error")
        return redirect(url_for("forum"))

    db.session.delete(post)
    db.session.commit()

    flash("Post deleted 🗑️", "success")
    return redirect(url_for("forum"))


@app.route("/forum/post/<int:post_id>/edit", methods=["GET", "POST"])
@login_required
def forum_edit(post_id):
    post = Forum_Posts.query.get_or_404(post_id)

    # Only allow owner (or admin) to edit
    if post.user_id != current_user.id and current_user.role != "admin":
        abort(403)

    if request.method == "GET":
        return render_template("forum_edit.html", post=post)

    # POST (save)
    title = request.form.get("title", "").strip()
    content = request.form.get("content", "").strip()

    if not title or not content:
        flash("Title and content are required.", "error")
        return redirect(url_for("forum_edit", post_id=post_id))

    post.title = title
    post.content = content
    db.session.commit()

    flash("Post updated ✅", "success")
    return redirect(url_for("forum"))


@app.post("/profile/upload-photo")
@login_required
def profile_upload_photo():
    file = request.files.get("photo")

    if not file or file.filename == "":
        flash("Please choose an image.", "error")
        return redirect(url_for("profile"))

    if not allowed_file(file.filename):
        flash("Only PNG/JPG/JPEG/WEBP allowed.", "error")
        return redirect(url_for("profile"))

    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = secure_filename(f"user_{current_user.id}.{ext}")
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    current_user.profile_pic = f"uploads/{filename}"
    db.session.commit()

    flash("Profile picture updated 📸", "success")
    return redirect(url_for("profile"))

@app.post("/profile/update")
@login_required
def profile_update():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").lower().strip()

    if not name:
        flash("Name cannot be empty.", "error")
        return redirect(url_for("profile"))

    if not email:
        flash("Email cannot be empty.", "error")
        return redirect(url_for("profile"))

    existing = User.query.filter(User.email == email, User.id != current_user.id).first()
    if existing:
        flash("That email is already used by another account.", "error")
        return redirect(url_for("profile"))

    current_user.name = name
    current_user.email = email
    db.session.commit()

    flash("Profile updated ✅", "success")
    return redirect(url_for("profile"))

@app.post("/profile/change-password")
@login_required
def profile_change_password():
    current_pw = request.form.get("current_password", "")
    new_pw = request.form.get("new_password", "")
    confirm = request.form.get("confirm_password", "")

    # If Google user with no password yet, allow setting password
    if current_user.provider == "google" and not current_user.password_hash:
        if not new_pw or len(new_pw) < 6:
            flash("New password must be at least 6 characters.", "error")
            return redirect(url_for("profile"))
        if new_pw != confirm:
            flash("New passwords do not match.", "error")
            return redirect(url_for("profile"))

        current_user.set_password(new_pw)
        db.session.commit()
        flash("Password set successfully ✅", "success")
        return redirect(url_for("profile"))

    # Local account: verify current password
    if not current_user.check_password(current_pw):
        flash("Current password is incorrect.", "error")
        return redirect(url_for("profile"))

    if not new_pw or len(new_pw) < 6:
        flash("New password must be at least 6 characters.", "error")
        return redirect(url_for("profile"))

    if new_pw != confirm:
        flash("New passwords do not match.", "error")
        return redirect(url_for("profile"))

    current_user.set_password(new_pw)
    db.session.commit()
    flash("Password updated ✅", "success")
    return redirect(url_for("profile"))

@app.post("/translation/<int:translation_id>/delete")
@login_required
def delete_translation(translation_id):
    t = Image_Input.query.filter_by(
        id=translation_id,
        user_id=current_user.id
    ).first()

    if not t:
        flash("Translation not found.", "error")
        return redirect(url_for("profile"))

    db.session.delete(t)
    db.session.commit()
    flash("Translation deleted 🗑️", "success")
    return redirect(url_for("profile"))

from flask import jsonify

@app.get("/translation/<int:translation_id>/ai")
@login_required
def translation_ai(translation_id):
    t = Image_Input.query.filter_by(id=translation_id, user_id=current_user.id).first()
    if not t:
        return jsonify({"ok": False, "error": "Not found"}), 404

    return jsonify({
        "ok": True,
        "filename": t.filename or "upload",
        "created_at": t.created_at.strftime("%Y-%m-%d %H:%M") if t.created_at else "",
        "ai_pattern": t.ai_pattern or ""
    })


@app.post("/profile/post/<int:post_id>/delete")
@login_required
def delete_forum_post_from_profile(post_id):
    post = Forum_Posts.query.filter_by(
        id=post_id,
        user_id=current_user.id
    ).first()

    if not post:
        flash("Post not found.", "error")
        return redirect(url_for("profile"))

    db.session.delete(post)
    db.session.commit()

    flash("Post deleted 🗑️", "success")
    return redirect(url_for("profile"))


@app.route("/tutorials")
@app.route("/tutorials", methods=["GET"])
def tutorials():
    # read filters (same style like forum)
    q = request.args.get("q", "").strip()
    cat = request.args.get("cat", "").strip()   # category_id
    lvl = request.args.get("lvl", "").strip()   # level text

    # ✅ categories must come from admin-added Categories table
    from sqlalchemy import case

    categories = (
        Categories.query
        .order_by(
            case(
                (Categories.name == "No Category", 0),
                (Categories.name == "Uncategorized", 0),
                else_=1
            ),
            Categories.name.asc()
        )
        .all()
    )

    # base query
    tutorials_q = (
        Tutorials.query
        .options(joinedload(Tutorials.category))
        .order_by(Tutorials.created_at.desc())
    )

    # filter by category_id
    if cat.isdigit():
        tutorials_q = tutorials_q.filter(Tutorials.category_id == int(cat))

    # filter by level
    if lvl:
        tutorials_q = tutorials_q.filter(Tutorials.level == lvl)

    # filter by keyword (title / tags)
    if q:
        like = f"%{q}%"
        tutorials_q = tutorials_q.filter(
            or_(
                Tutorials.title.ilike(like),
                Tutorials.tags.ilike(like),
            )
        )

    tutorials_db = tutorials_q.all()

    # build view list (same structure your template already uses)
    tutorials_view = []
    for t in tutorials_db:
        tag_list = [x.strip() for x in (t.tags or "").split(",") if x.strip()]
        tutorials_view.append({
            "id": t.id,
            "title": t.title,
            "category": t.category.name if t.category else "",
            "category_id": t.category_id or "",
            "level": t.level or "",
            "tags": tag_list,
            "youtube_url": t.youtube_url,
            "created_at": t.created_at,
        })

    # ✅ also provide levels list (you can keep preset OR make dynamic)
    levels = ["Beginner", "Intermediate", "Advanced"]

    return render_template(
        "tutorials.html",
        tutorials=tutorials_view,
        categories=categories,   # ✅ THIS is the important part
        levels=levels,
        q=q,
        cat=cat,
        lvl=lvl
    )

# ======================= ADMIN AREA =========================

@app.route("/admin")
@admin_required
def admin_home():
    return redirect(url_for("admin_profile"))


@app.route("/admin/profile")
@admin_required
def admin_profile():
    stats = {
        "users": User.query.count(),
        "posts": Forum_Posts.query.count(),
        "tutorials": Tutorials.query.count(),
        "categories": Categories.query.count(),
    }

    recent_posts = (
        Forum_Posts.query
        .options(joinedload(Forum_Posts.user))
        .order_by(Forum_Posts.created_at.desc())
        .limit(5)
        .all()
    )

    return render_template(
        "admin/profile.html",
        user=current_user,
        stats=stats,
        recent_posts=recent_posts
    )


# ---------------- ADMIN: MANAGE FORUM ----------------

@app.route("/admin/forum")
@admin_required
def admin_manage_forum():
    q = request.args.get("q", "").strip()
    cat = request.args.get("cat", "").strip()

    from sqlalchemy import case

    categories = (
        Categories.query
        .order_by(
            case(
                (Categories.name == "No Category", 0),
                (Categories.name == "Uncategorized", 0),
                else_=1
            ),
            Categories.name.asc()
        )
        .all()
    )

    posts_q = (
        Forum_Posts.query
        .options(joinedload(Forum_Posts.user), joinedload(Forum_Posts.category))
        .order_by(Forum_Posts.created_at.desc())
    )

    if cat.isdigit():
        posts_q = posts_q.filter(Forum_Posts.category_id == int(cat))

    if q:
        like = f"%{q}%"
        posts_q = (
            posts_q.join(User)
            .filter(or_(
                Forum_Posts.title.ilike(like),
                Forum_Posts.content.ilike(like),
                User.name.ilike(like),
                User.email.ilike(like),
            ))
        )

    posts = posts_q.all()

    return render_template(
        "admin/manage_forum.html",
        posts=posts,
        categories=categories,
        q=q,
        cat=cat
    )


@app.post("/admin/forum/post/<int:post_id>/reply")
@admin_required
def admin_reply_forum(post_id):
    post = Forum_Posts.query.get_or_404(post_id)
    reply = request.form.get("reply", "").strip()

    if not reply:
        flash("Reply cannot be empty.", "error")
        return redirect(url_for("admin_manage_forum"))

    admin_name = current_user.name or "Admin"
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M")

    post.content += (
        "\n\n---\n"
        f"ADMIN REPLY ({timestamp})\n"
        f"{admin_name}:\n"
        f"{reply}\n"
        "---\n"
    )

    db.session.commit()
    flash("Admin reply posted ✅", "success")
    return redirect(url_for("admin_manage_forum"))


@app.post("/admin/forum/post/<int:post_id>/delete")
@admin_required
def admin_delete_any_post(post_id):
    post = Forum_Posts.query.get_or_404(post_id)
    reason = request.form.get("reason", "").strip()

    if not reason:
        flash("Delete reason is required.", "error")
        return redirect(url_for("admin_manage_forum"))

    db.session.delete(post)
    db.session.commit()

    flash("Post deleted 🗑️", "success")
    return redirect(url_for("admin_manage_forum"))


# ---------------- ADMIN: MANAGE CATEGORIES ----------------

@app.route("/admin/categories")
@admin_required
def admin_manage_categories():
    from sqlalchemy import case

    categories = (
        Categories.query
        .order_by(
            case(
                (Categories.name == "No Category", 0),
                (Categories.name == "Uncategorized", 0),
                else_=1
            ),
            Categories.name.asc()
        )
        .all()
    )

    tutorials = (
        Tutorials.query
        .options(joinedload(Tutorials.category))
        .order_by(Tutorials.created_at.desc())
        .all()
    )

    tutorials_by_category = {c.id: [] for c in categories}
    uncategorized = []

    for t in tutorials:
        if t.category_id:
            tutorials_by_category[t.category_id].append(t)
        else:
            uncategorized.append(t)

    return render_template(
        "admin/manage_categories.html",
        categories=categories,
        tutorials_by_category=tutorials_by_category,
        uncategorized_tutorials=uncategorized
    )


@app.post("/admin/categories/new")
@admin_required
def admin_create_category():
    name = request.form.get("name", "").strip()
    description = request.form.get("description", "").strip()

    if not name:
        flash("Category name required.", "error")
        return redirect(url_for("admin_manage_categories"))

    if Categories.query.filter_by(name=name).first():
        flash("Category already exists.", "error")
        return redirect(url_for("admin_manage_categories"))

    db.session.add(Categories(name=name, description=description or None))
    db.session.commit()
    flash("Category created ✅", "success")
    return redirect(url_for("admin_manage_categories"))

@app.post("/admin/categories/<int:cat_id>/edit")
@admin_required
def admin_edit_category(cat_id):
    name = request.form.get("name", "").strip()
    desc = request.form.get("description", "").strip()

    if not name:
        flash("Category name cannot be empty.", "error")
        return redirect(url_for("admin_manage_categories"))

    c = Categories.query.get_or_404(cat_id)
    c.name = name
    c.description = desc or None
    db.session.commit()

    flash("Category updated successfully!", "success")
    return redirect(url_for("admin_manage_categories"))


@app.post("/admin/categories/<int:cat_id>/delete")
@admin_required
def admin_delete_category(cat_id):
    c = Categories.query.get_or_404(cat_id)

    if Forum_Posts.query.filter_by(category_id=c.id).count() > 0:
        flash("Category is in use.", "error")
        return redirect(url_for("admin_manage_categories"))

    db.session.delete(c)
    db.session.commit()
    flash("Category deleted 🗑️", "success")
    return redirect(url_for("admin_manage_categories"))


# ---------------- ADMIN: MANAGE TUTORIALS ----------------

@app.route("/admin/tutorials")
@admin_required
def admin_manage_tutorials():
    tutorials = Tutorials.query.order_by(Tutorials.created_at.desc()).all()
    from sqlalchemy import case

    categories = (
        Categories.query
        .order_by(
            case(
                (Categories.name == "No Category", 0),
                (Categories.name == "Uncategorized", 0),
                else_=1
            ),
            Categories.name.asc()
        )
        .all()
    )
    return render_template(
        "admin/manage_tutorials.html",
        tutorials=tutorials,
        categories=categories
    )


@app.post("/admin/tutorials/new")
@admin_required
def admin_create_tutorial():
    db.session.add(
        Tutorials(
            title=request.form["title"].strip(),
            category_id=int(request.form["category_id"]) if request.form["category_id"].isdigit() else None,
            level=request.form.get("level"),
            tags=request.form.get("tags"),
            youtube_url=request.form["youtube_url"],
            created_by=current_user.id
        )
    )
    db.session.commit()
    flash("Tutorial created ✅", "success")
    return redirect(url_for("admin_manage_tutorials"))


@app.post("/admin/tutorials/<int:tutorial_id>/edit")
@admin_required
def admin_edit_tutorial(tutorial_id):
    t = Tutorials.query.get_or_404(tutorial_id)

    title = request.form.get("title", "").strip()
    category_id = request.form.get("category_id", "").strip()
    level = request.form.get("level", "").strip()
    tags = request.form.get("tags", "").strip()
    youtube_url = request.form.get("youtube_url", "").strip()

    if not title or not youtube_url:
        flash("Title and YouTube URL are required.", "error")
        return redirect(url_for("admin_manage_tutorials"))

    if ("youtube.com" not in youtube_url) and ("youtu.be" not in youtube_url):
        flash("Please enter a valid YouTube URL.", "error")
        return redirect(url_for("admin_manage_tutorials"))

    t.title = title
    t.category_id = int(category_id) if category_id.isdigit() else None
    t.level = level or None
    t.tags = tags or None
    t.youtube_url = youtube_url

    db.session.commit()
    flash("Tutorial updated successfully!", "success")
    return redirect(url_for("admin_manage_tutorials"))


@app.post("/admin/tutorials/<int:tutorial_id>/delete")
@admin_required
def admin_delete_tutorial(tutorial_id):
    t = Tutorials.query.get_or_404(tutorial_id)
    db.session.delete(t)
    db.session.commit()
    flash("Tutorial deleted 🗑️", "success")
    return redirect(url_for("admin_manage_tutorials"))


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
