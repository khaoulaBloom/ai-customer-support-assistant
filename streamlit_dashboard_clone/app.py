from base64 import b64encode
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import streamlit as st
import streamlit.components.v1 as components


st.set_page_config(page_title="AI Customer Support Dashboard", layout="wide")

base_dir = Path(__file__).parent
styles_dir = base_dir / "styles"
component_dir = base_dir / "component"
data_dir = base_dir / "data"
users_db_path = data_dir / "users.json"
css = "\n".join(path.read_text(encoding="utf-8") for path in sorted(styles_dir.glob("*.css")))


def image_data_uri(path: Path) -> str:
    suffix = path.suffix.lower()
    encoded = b64encode(path.read_bytes()).decode("ascii")
    if suffix == ".svg":
        return f"data:image/svg+xml;base64,{encoded}"
    if suffix == ".png":
        return f"data:image/png;base64,{encoded}"
    if suffix in {".jpg", ".jpeg"}:
        return f"data:image/jpeg;base64,{encoded}"
    raise ValueError(f"Unsupported image format: {path}")


def first_existing(paths: list[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(f"No image found in: {[str(p) for p in paths]}")


@st.cache_resource
def get_analyze_ticket_fn():
    root = base_dir.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from src.analyze_ticket import analyze_ticket

    return analyze_ticket


def fallback_analysis(text: str) -> dict:
    from src.labeling import assign_label

    category = assign_label(text)
    fallback_replies = {
        "billing": "We're sorry about the payment issue. Please verify your billing information or contact support for assistance.",
        "account": "Please try resetting your password using the 'Forgot Password' option. If the issue continues, contact our support team.",
        "technical": "We're sorry for the inconvenience. Please try restarting the app or reinstalling it. If the problem continues, contact support.",
        "refund": "We understand your concern. Our support team will review your refund request and get back to you shortly.",
        "subscription": "You can manage or update your subscription from your account settings. If you experience issues, our support team can help.",
        "general": "Thank you for reaching out. Our support team will review your request and assist you shortly.",
    }
    return {
        "category": category,
        "summary": text.strip(),
        "suggested_reply": fallback_replies.get(category, fallback_replies["general"]),
        "similar_tickets": [],
    }


def derive_status(category: str) -> str:
    category = str(category).strip().lower()
    if category in {"billing", "refund"}:
        return "High"
    if category in {"technical"}:
        return "Medium"
    return "Low"


def ensure_users_db() -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    if not users_db_path.exists():
        users_db_path.write_text("[]", encoding="utf-8")


def read_users() -> list[dict]:
    ensure_users_db()
    try:
        raw = json.loads(users_db_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except Exception:
        return []


def write_users(users: list[dict]) -> None:
    ensure_users_db()
    users_db_path.write_text(json.dumps(users, indent=2), encoding="utf-8")


def normalize_email(email: str) -> str:
    return str(email).strip().lower()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def find_user_by_email(email: str) -> dict | None:
    normalized = normalize_email(email)
    for user in read_users():
        if normalize_email(user.get("email", "")) == normalized:
            return user
    return None


def create_user(full_name: str, email: str, password: str) -> tuple[bool, str]:
    users = read_users()
    normalized = normalize_email(email)
    if any(normalize_email(u.get("email", "")) == normalized for u in users):
        return False, "Account already exists. Please log in."

    users.append(
        {
            "full_name": full_name.strip(),
            "email": normalized,
            "password_hash": hash_password(password),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    write_users(users)
    return True, ""


def validate_credentials(email: str, password: str) -> tuple[bool, str]:
    user = find_user_by_email(email)
    if not user:
        return False, "Account not found. Please sign up first."
    if user.get("password_hash", "") != hash_password(password):
        return False, "Incorrect password."
    return True, ""


avatar = image_data_uri(base_dir / "assets" / "robot-avatar.svg")
assistant_path = first_existing(
    [
        base_dir / "assets" / "robot-assistant.svg",
        base_dir / "assets" / "robot.png",
        base_dir / "assets" / "robot-assistant.png",
        base_dir / "assets" / "robot.svg",
    ]
)
assistant = image_data_uri(assistant_path)

if "message" not in st.session_state:
    st.session_state.message = ""
if "result" not in st.session_state:
    st.session_state.result = {}
if "show_results" not in st.session_state:
    st.session_state.show_results = False
if "error" not in st.session_state:
    st.session_state.error = ""
if "last_event_ts" not in st.session_state:
    st.session_state.last_event_ts = ""
if "active_page" not in st.session_state:
    st.session_state.active_page = "home"
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "auth_error" not in st.session_state:
    st.session_state.auth_error = ""
if "user_email" not in st.session_state:
    st.session_state.user_email = ""
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"
if "history_rows" not in st.session_state:
    st.session_state.history_rows = []

ensure_users_db()

# Host page cosmetics only.
st.markdown(
    """
    <style>
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"],
      .stApp,
      .stApp > div,
      .main,
      .main .block-container {
        background: radial-gradient(circle at 36% 15%, #f3f0f8 0%, #ece7f4 55%, #e6e1ef 100%) !important;
      }

      .main .block-container {
        padding: 0 !important;
        max-width: 100% !important;
      }

      header,
      #MainMenu,
      footer,
      [data-testid="stToolbar"],
      [data-testid="stDecoration"] {
        display: none !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

support_dashboard = components.declare_component(
    "support_dashboard_component",
    path=str(component_dir),
)

payload = {
    "css": css,
    "avatar": avatar,
    "assistant": assistant,
    "message": st.session_state.message,
    "show_results": st.session_state.show_results,
    "category": st.session_state.result.get("category", "") if st.session_state.show_results else "",
    "summary": st.session_state.result.get("summary", "") if st.session_state.show_results else "",
    "suggested_reply": st.session_state.result.get("suggested_reply", "") if st.session_state.show_results else "",
    "similar_tickets": st.session_state.result.get("similar_tickets", []) if st.session_state.show_results else [],
    "active_page": st.session_state.active_page,
    "authenticated": st.session_state.authenticated,
    "auth_error": st.session_state.auth_error,
    "user_email": st.session_state.user_email,
    "auth_mode": st.session_state.auth_mode,
    "history_rows": st.session_state.history_rows[:20],
    "history_total": len(st.session_state.history_rows),
    "history_avg_response": "< 2",
}

component_event = support_dashboard(data=payload, key="support_dashboard", default=None)

if isinstance(component_event, dict) and component_event.get("action") in {"analyze", "navigate", "login", "logout", "signup", "switch_auth"}:
    event_ts = str(component_event.get("event_ts", ""))

    if event_ts and event_ts == st.session_state.last_event_ts:
        pass
    else:
        st.session_state.last_event_ts = event_ts
        action = component_event.get("action")

        if action == "login":
            email = str(component_event.get("email", "")).strip()
            password = str(component_event.get("password", "")).strip()
            if not email or not password:
                st.session_state.authenticated = False
                st.session_state.auth_error = "Please enter email and password."
            else:
                ok, err = validate_credentials(email, password)
                if ok:
                    st.session_state.authenticated = True
                    st.session_state.user_email = normalize_email(email)
                    st.session_state.auth_error = ""
                    st.session_state.auth_mode = "login"
                    st.session_state.active_page = "home"
                else:
                    st.session_state.authenticated = False
                    st.session_state.auth_error = err
        elif action == "signup":
            full_name = str(component_event.get("full_name", "")).strip()
            email = str(component_event.get("email", "")).strip()
            password = str(component_event.get("password", "")).strip()
            confirm_password = str(component_event.get("confirm_password", "")).strip()
            if not full_name or not email or not password or not confirm_password:
                st.session_state.authenticated = False
                st.session_state.auth_error = "Please fill all sign up fields."
            elif "@" not in email or "." not in email.split("@")[-1]:
                st.session_state.authenticated = False
                st.session_state.auth_error = "Please enter a valid email address."
            elif password != confirm_password:
                st.session_state.authenticated = False
                st.session_state.auth_error = "Password and confirm password do not match."
            elif len(password) < 6:
                st.session_state.authenticated = False
                st.session_state.auth_error = "Password must be at least 6 characters."
            else:
                created, err = create_user(full_name, email, password)
                if created:
                    # Auto-login after successful sign up.
                    st.session_state.authenticated = True
                    st.session_state.user_email = normalize_email(email)
                    st.session_state.auth_error = ""
                    st.session_state.auth_mode = "login"
                    st.session_state.active_page = "home"
                else:
                    st.session_state.authenticated = False
                    st.session_state.auth_error = err
        elif action == "switch_auth":
            mode = str(component_event.get("mode", "login")).strip().lower()
            if mode in {"login", "signup"}:
                st.session_state.auth_mode = mode
                st.session_state.auth_error = ""
        elif action == "logout":
            st.session_state.authenticated = False
            st.session_state.auth_error = ""
            st.session_state.auth_mode = "login"
            st.session_state.user_email = ""
        elif action == "navigate":
            if not st.session_state.authenticated:
                st.rerun()
            page = str(component_event.get("page", "analyze")).strip().lower()
            if page in {"home", "analyze", "history", "settings"}:
                st.session_state.active_page = page
        elif action == "analyze":
            if not st.session_state.authenticated:
                st.rerun()
            message = str(component_event.get("message", "")).strip()
            st.session_state.active_page = "analyze"
            st.session_state.message = message

            if not message:
                st.session_state.show_results = False
                st.session_state.result = {}
                st.session_state.error = ""
            else:
                try:
                    analyze_ticket = get_analyze_ticket_fn()
                    result = analyze_ticket(message) or {}
                    st.session_state.result = result
                    st.session_state.show_results = True
                    st.session_state.error = ""
                    row = {
                        "id": f"#{1300 + len(st.session_state.history_rows) + 1}",
                        "date": datetime.now().strftime("%B %d, %Y"),
                        "category": str(st.session_state.result.get("category", "General")).title(),
                        "summary": str(st.session_state.result.get("summary", "")).strip() or message,
                        "status": derive_status(st.session_state.result.get("category", "general")),
                        "status_variant": "",
                    }
                    st.session_state.history_rows = [row] + st.session_state.history_rows
                    st.session_state.history_rows = st.session_state.history_rows[:50]
                except Exception as exc:
                    st.session_state.result = {}
                    st.session_state.show_results = False
                    st.session_state.error = str(exc)

        st.rerun()
