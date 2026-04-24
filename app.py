# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os
from datetime import datetime, timedelta
import json

try:
    import mysql.connector
    from mysql.connector import Error
except ImportError:
    mysql = None
    Error = Exception

app = Flask(__name__)
app.secret_key = "secret123"

app.config["MYSQL_HOST"] = os.getenv("MYSQL_HOST", "localhost")
app.config["MYSQL_USER"] = os.getenv("MYSQL_USER", "root")
app.config["MYSQL_PASSWORD"] = os.getenv("MYSQL_PASSWORD", "")
app.config["MYSQL_DB"] = os.getenv("MYSQL_DB", "toxic_comment_db")

# ---------------- LOAD MODEL ----------------
model_path = "toxic_fast_model"

try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    model_loaded = True
    print("Model loaded successfully")
except:
    print("Model not found. Toxic detection disabled.")
    model_loaded = False

# ---------------- DATA STORAGE ----------------
clean_comments = []
blocked_comments = []
logs = []

BLOCK_REASON_OPTIONS = [
    "Toxic Language",
    "Hate Speech",
    "Spam Abuse",
    "Threat Content",
    "Manual Admin Action"
]

DURATION_OPTIONS = {
    "1 Day": 1,
    "7 Days": 7,
    "30 Days": 30,
    "Permanent": None
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_JSON_PATH = os.path.join(BASE_DIR, "users.json")
BLOCKED_USERS_JSON_PATH = os.path.join(BASE_DIR, "blocked_users.json")


def get_db_connection():
    if mysql is None:
        return None

    return mysql.connector.connect(
        host=app.config["MYSQL_HOST"],
        user=app.config["MYSQL_USER"],
        password=app.config["MYSQL_PASSWORD"],
        database=app.config["MYSQL_DB"]
    )


def ensure_json_file(path, default_data):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(default_data, file, indent=2)


def load_json_data(path, default_data):
    ensure_json_file(path, default_data)
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else default_data
    except (json.JSONDecodeError, OSError):
        return default_data


def save_json_data(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def get_storage_status():
    try:
        connection = get_db_connection()
        if connection is None:
            return "json", "Using Local JSON Storage"

        if connection.is_connected():
            connection.close()
            return "mysql", "Connected to MySQL"
    except Error:
        pass

    return "json", "Using Local JSON Storage"


def normalize_datetime(value):
    if not value:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def get_next_json_id(items):
    if not items:
        return 1
    return max(int(item.get("id", 0)) for item in items) + 1


def fetch_blocked_users(search_term=""):
    search_term = (search_term or "").strip()
    blocked_users = []
    total_blocked = 0
    db_error = None
    storage_mode, storage_label = get_storage_status()

    if storage_mode == "json":
        blocked_users = load_json_data(BLOCKED_USERS_JSON_PATH, [])
        blocked_users = [user for user in blocked_users if user.get("status") == "blocked"]

        if search_term:
            needle = search_term.lower()
            blocked_users = [
                user for user in blocked_users
                if needle in str(user.get("username", "")).lower() or needle in str(user.get("email", "")).lower()
            ]

        blocked_users.sort(key=lambda item: (item.get("blocked_at") or "", item.get("id", 0)), reverse=True)
        total_blocked = len(load_json_data(BLOCKED_USERS_JSON_PATH, []))
        total_blocked = len([user for user in load_json_data(BLOCKED_USERS_JSON_PATH, []) if user.get("status") == "blocked"])
        return blocked_users, total_blocked, db_error, storage_label

    connection = None
    cursor = None

    try:
        connection = get_db_connection()

        if connection is None:
            return blocked_users, total_blocked, None, "Using Local JSON Storage"

        cursor = connection.cursor(dictionary=True)

        count_query = """
            SELECT COUNT(*) AS total
            FROM blocked_users
            WHERE status = %s
        """
        cursor.execute(count_query, ("blocked",))
        count_row = cursor.fetchone() or {}
        total_blocked = count_row.get("total", 0)

        list_query = """
            SELECT id, user_id, username, email, reason, duration, blocked_at, unblock_at, status
            FROM blocked_users
            WHERE status = %s
        """
        params = ["blocked"]

        if search_term:
            list_query += " AND (username LIKE %s OR email LIKE %s)"
            wildcard = f"%{search_term}%"
            params.extend([wildcard, wildcard])

        list_query += " ORDER BY blocked_at DESC, id DESC"

        cursor.execute(list_query, tuple(params))
        blocked_users = cursor.fetchall()

    except Error as exc:
        db_error = str(exc)
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()

    return blocked_users, total_blocked, db_error, storage_label


def fetch_user_suggestions():
    user_options = []
    db_error = None
    storage_mode, storage_label = get_storage_status()

    if storage_mode == "json":
        user_options = load_json_data(USERS_JSON_PATH, [])
        user_options.sort(key=lambda item: (str(item.get("username", "")).lower(), str(item.get("email", "")).lower()))
        return user_options[:250], db_error, storage_label

    connection = None
    cursor = None

    try:
        connection = get_db_connection()

        if connection is None:
            return user_options, None, "Using Local JSON Storage"

        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT id, username, email, status
            FROM users
            ORDER BY username ASC, email ASC
            LIMIT 250
            """
        )
        user_options = cursor.fetchall()

    except Error as exc:
        db_error = str(exc)
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()

    return user_options, db_error, storage_label


def calculate_unblock_at(duration_label):
    days = DURATION_OPTIONS.get(duration_label)
    if days is None:
        return None
    return datetime.now() + timedelta(days=days)


def manual_block_existing_user(identifier, reason, duration):
    identifier = (identifier or "").strip()

    if not identifier:
        return False, "Username or email is required."

    if reason not in BLOCK_REASON_OPTIONS:
        return False, "Invalid block reason selected."

    if duration not in DURATION_OPTIONS:
        return False, "Invalid duration selected."

    storage_mode, _ = get_storage_status()

    if storage_mode == "json":
        users = load_json_data(USERS_JSON_PATH, [])
        blocked_users = load_json_data(BLOCKED_USERS_JSON_PATH, [])

        user = next(
            (
                item for item in users
                if str(item.get("username", "")).strip() == identifier or str(item.get("email", "")).strip() == identifier
            ),
            None
        )

        if not user:
            return False, "User not found in users.json."

        existing_block = next(
            (
                item for item in blocked_users
                if item.get("user_id") == user.get("id") and item.get("status") == "blocked"
            ),
            None
        )

        if existing_block or user.get("status") == "blocked":
            return False, "This user is already blocked."

        blocked_at = datetime.now()
        unblock_at = calculate_unblock_at(duration)

        user["status"] = "blocked"
        blocked_users.append({
            "id": get_next_json_id(blocked_users),
            "user_id": user.get("id"),
            "username": user.get("username", ""),
            "email": user.get("email", ""),
            "reason": reason,
            "duration": duration,
            "blocked_at": normalize_datetime(blocked_at),
            "unblock_at": normalize_datetime(unblock_at),
            "status": "blocked"
        })

        save_json_data(USERS_JSON_PATH, users)
        save_json_data(BLOCKED_USERS_JSON_PATH, blocked_users)
        logs.append(f"Admin manually blocked user {user.get('username')} ({user.get('email')})")
        return True, None

    connection = None
    cursor = None

    try:
        connection = get_db_connection()

        if connection is None:
            return False, "MySQL connector not installed."

        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT id, username, email, status
            FROM users
            WHERE username = %s OR email = %s
            LIMIT 1
            """,
            (identifier, identifier)
        )
        user = cursor.fetchone()

        if not user:
            return False, "User not found in users table."

        cursor.execute(
            """
            SELECT id
            FROM blocked_users
            WHERE user_id = %s AND status = %s
            LIMIT 1
            """,
            (user["id"], "blocked")
        )
        existing_block = cursor.fetchone()

        if existing_block or user.get("status") == "blocked":
            return False, "This user is already blocked."

        blocked_at = datetime.now()
        unblock_at = calculate_unblock_at(duration)

        cursor.execute(
            """
            UPDATE users
            SET status = %s
            WHERE id = %s
            """,
            ("blocked", user["id"])
        )
        cursor.execute(
            """
            INSERT INTO blocked_users (user_id, username, email, reason, duration, blocked_at, unblock_at, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user["id"],
                user["username"],
                user["email"],
                reason,
                duration,
                blocked_at,
                unblock_at,
                "blocked"
            )
        )
        connection.commit()
        logs.append(f"Admin manually blocked user {user['username']} ({user['email']})")
        return True, None

    except Error as exc:
        if connection and connection.is_connected():
            connection.rollback()
        return False, str(exc)
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


def unblock_blocked_user(block_id):
    storage_mode, _ = get_storage_status()

    if storage_mode == "json":
        users = load_json_data(USERS_JSON_PATH, [])
        blocked_users = load_json_data(BLOCKED_USERS_JSON_PATH, [])

        block_record = next((item for item in blocked_users if int(item.get("id", 0)) == int(block_id)), None)

        if not block_record:
            return False, "Blocked record not found."

        if block_record.get("status") != "blocked":
            return False, "This record is already inactive."

        for user in users:
            if user.get("id") == block_record.get("user_id"):
                user["status"] = "active"
                break

        block_record["status"] = "unblocked"
        block_record["unblock_at"] = normalize_datetime(datetime.now())

        save_json_data(USERS_JSON_PATH, users)
        save_json_data(BLOCKED_USERS_JSON_PATH, blocked_users)
        logs.append(f"Blocked user {block_record.get('username')} ({block_record.get('email')}) was unblocked by admin")
        return True, None

    connection = None
    cursor = None

    try:
        connection = get_db_connection()

        if connection is None:
            return False, "MySQL connector not installed."

        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT id, user_id, username, email, status
            FROM blocked_users
            WHERE id = %s
            LIMIT 1
            """,
            (block_id,)
        )
        block_record = cursor.fetchone()

        if not block_record:
            return False, "Blocked record not found."

        if block_record.get("status") != "blocked":
            return False, "This record is already inactive."

        cursor.execute(
            """
            UPDATE blocked_users
            SET status = %s, unblock_at = %s
            WHERE id = %s
            """,
            ("unblocked", datetime.now(), block_id)
        )
        cursor.execute(
            """
            UPDATE users
            SET status = %s
            WHERE id = %s
            """,
            ("active", block_record["user_id"])
        )
        connection.commit()

        logs.append(f"Blocked user {block_record['username']} ({block_record['email']}) was unblocked by admin")
        return True, None

    except Error as exc:
        if connection and connection.is_connected():
            connection.rollback()
        return False, str(exc)
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


def delete_block_record(block_id):
    storage_mode, _ = get_storage_status()

    if storage_mode == "json":
        users = load_json_data(USERS_JSON_PATH, [])
        blocked_users = load_json_data(BLOCKED_USERS_JSON_PATH, [])
        block_record = next((item for item in blocked_users if int(item.get("id", 0)) == int(block_id)), None)

        if not block_record:
            return False, "Blocked record not found."

        if block_record.get("status") == "blocked":
            for user in users:
                if user.get("id") == block_record.get("user_id"):
                    user["status"] = "active"
                    break

        blocked_users = [item for item in blocked_users if int(item.get("id", 0)) != int(block_id)]
        save_json_data(USERS_JSON_PATH, users)
        save_json_data(BLOCKED_USERS_JSON_PATH, blocked_users)
        logs.append(f"Blocked record deleted for {block_record.get('username')} ({block_record.get('email')})")
        return True, None

    connection = None
    cursor = None

    try:
        connection = get_db_connection()

        if connection is None:
            return False, "MySQL connector not installed."

        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT id, user_id, username, email, status
            FROM blocked_users
            WHERE id = %s
            LIMIT 1
            """,
            (block_id,)
        )
        block_record = cursor.fetchone()

        if not block_record:
            return False, "Blocked record not found."

        if block_record.get("status") == "blocked":
            cursor.execute(
                """
                UPDATE users
                SET status = %s
                WHERE id = %s
                """,
                ("active", block_record["user_id"])
            )

        cursor.execute(
            """
            DELETE FROM blocked_users
            WHERE id = %s
            """,
            (block_id,)
        )
        connection.commit()
        logs.append(f"Blocked record deleted for {block_record['username']} ({block_record['email']})")
        return True, None

    except Error as exc:
        if connection and connection.is_connected():
            connection.rollback()
        return False, str(exc)
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()

# ---------------- TOXIC CHECK ----------------
def is_toxic(comment):

    if not model_loaded:
        return False

    with torch.no_grad():
        inputs = tokenizer(
            comment,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        outputs = model(**inputs)

        probs = torch.sigmoid(outputs.logits)
        prediction = (probs > 0.5).int()

        return prediction.sum().item() > 0


# ---------------- AUTH ----------------
def admin_required():
    return session.get("admin")


# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------- COMMENT PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():

    comment = request.form.get("comment")

    if not comment:
        return jsonify({
            "status": "error",
            "message": "Comment cannot be empty"
        })

    if is_toxic(comment):

        blocked_comments.append(comment)
        logs.append("Blocked toxic comment: " + comment)

        return jsonify({
            "status": "blocked",
            "message": "🚫 Toxic comment detected"
        })

    clean_comments.append(comment)
    logs.append("Clean comment accepted: " + comment)

    return jsonify({
        "status": "clean",
        "message": "✅ Comment posted successfully"
    })


# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():

    error = None

    if request.method == "POST":

        username = request.form.get("username")
        password = request.form.get("password")

        if username == "admin" and password == "admin123":
            session["admin"] = True
            return redirect(url_for("admin_dashboard"))

        else:
            error = "Invalid Credentials"

    return render_template("login.html", error=error)


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():

    session.clear()
    return redirect(url_for("home"))


# ---------------- ADMIN DASHBOARD ----------------
@app.route("/admin")
def admin_dashboard():

    if not admin_required():
        return redirect(url_for("login"))

    return render_template(
        "admin-dashboard.html",
        comments=clean_comments
    )


# ---------------- ADMIN LOGS ----------------
@app.route("/admin/logs")
def admin_logs():

    if not admin_required():
        return redirect(url_for("login"))

    return render_template(
        "admin-logs.html",
        logs=logs
    )


# ---------------- BLOCKED COMMENTS ----------------
@app.route("/admin/blocked")
def admin_blocked():
    if not admin_required():
        return redirect(url_for("login"))

    return redirect(url_for("blocked_users"))


@app.route("/blocked_users")
def blocked_users():

    if not admin_required():
        return redirect(url_for("login"))

    search = request.args.get("search", "").strip()
    blocked, total_blocked, db_error, storage_label = fetch_blocked_users(search)
    user_options, user_error, _ = fetch_user_suggestions()

    if not db_error and user_error:
        db_error = user_error

    return render_template(
        "admin-blocked.html",
        blocked=blocked,
        total_blocked=total_blocked,
        search=search,
        db_error=db_error,
        storage_label=storage_label,
        user_options=user_options,
        reason_options=BLOCK_REASON_OPTIONS,
        duration_options=list(DURATION_OPTIONS.keys())
    )


@app.route("/manual_block_user", methods=["POST"])
def manual_block_user():

    if not admin_required():
        return redirect(url_for("login"))

    identifier = request.form.get("user_identifier", "").strip()
    reason = request.form.get("reason", "").strip()
    duration = request.form.get("duration", "").strip()
    search = request.args.get("search", "").strip()

    success, error = manual_block_existing_user(identifier, reason, duration)

    if success:
        return redirect(url_for("blocked_users", search=search, status="blocked_success"))

    return redirect(
        url_for(
            "blocked_users",
            search=search,
            status="error",
            message=error or "Unable to block the selected user."
        )
    )


@app.route("/unblock_user/<int:user_id>", methods=["POST"])
def unblock_user(user_id):

    if not admin_required():
        return redirect(url_for("login"))

    success, error = unblock_blocked_user(user_id)
    search = request.args.get("search", "").strip()

    if success:
        return redirect(url_for("blocked_users", search=search, status="unblocked"))

    return redirect(url_for("blocked_users", search=search, status="error", message=error or "Unable to unblock user"))


@app.route("/delete_block/<int:block_id>", methods=["POST"])
def delete_block(block_id):

    if not admin_required():
        return redirect(url_for("login"))

    search = request.args.get("search", "").strip()
    success, error = delete_block_record(block_id)

    if success:
        return redirect(url_for("blocked_users", search=search, status="deleted"))

    return redirect(
        url_for(
            "blocked_users",
            search=search,
            status="error",
            message=error or "Unable to delete blocked record."
        )
    )


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
