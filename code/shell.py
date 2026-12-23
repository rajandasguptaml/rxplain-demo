"""Page frame shared by every page: header (title, day/night switch, account menu), sign-in dialog,
account page and footer. Built on Streamlit 1.68 (st.navigation, st.dialog, st.html with scripts).

Theme: Streamlit keeps the viewer's choice in the browser (localStorage key stActiveTheme-<path>-v2). The
day/night switch writes that key for every page path and reloads; a first visit is set to night.
Sign-in: optional and off unless Brand.accounts_on is True. When on, a random session token is kept in a
cookie and the server stores only its hash. When off, no account file is read or written and no sign-in shows.
"""
import datetime as dt
import html
import json
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st

import accounts as A


@dataclass
class Brand:
    name: str
    tagline: str
    cookie: str
    accounts_path: Path
    page_paths: list = field(default_factory=list)  # url paths of all pages, "" for the default page
    t: object = None  # translation function t(en, bn); None means English only
    accounts_on: bool = False  # sign-in and the account file; off by default

    def tr(self, en, bn=None):
        return self.t(en, bn or en) if self.t else en


def esc(x):
    return html.escape(str(x))


def css(path):
    p = Path(path)
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def _accounts(path):
    return A.Accounts(path)


def accounts(brand):
    return _accounts(str(brand.accounts_path))


# ------------------------------------------------------------------ browser-side helpers
def _script(js):
    st.html(f"<script>{js}</script>", unsafe_allow_javascript=True)


def _theme_js(brand, want, reload=True):
    paths = json.dumps(["/" + p.strip("/") for p in brand.page_paths] + ["/"])
    return (f"(function(){{const w={json.dumps(want)};const ps=new Set({paths});ps.add(window.location.pathname);"
            "const base=window.location.pathname.replace(/\\/[^/]*$/,'');"
            "for(const p of [...ps]){ps.add(base+p);}"
            "for(const p of ps){window.localStorage.setItem('stActiveTheme-'+p+'-v2',JSON.stringify(w));}"
            + ("window.location.reload();" if reload else "") + "})();")


def theme_boot(brand):
    """A first visit (no stored choice) becomes night. Emitted on every run: the script only acts once."""
    if st.session_state.get("_theme_to"):
        _script(_theme_js(brand, st.session_state["_theme_to"]))
        return
    dark = st.context.theme.type == "dark"
    unset = json.dumps(json.dumps("System"))  # Streamlit stores "System" until the viewer picks a theme
    body = _theme_js(brand, "Dark", reload=not dark)[len("(function(){"):-len("})();")]
    _script("(function(){const k='stActiveTheme-'+window.location.pathname+'-v2';"
            f"const v=window.localStorage.getItem(k);if(v===null||v==={unset}){{" + body + "}})();")


def _cookie_js(name, value, max_age):
    return (f"document.cookie='{name}={value}; Max-Age={max_age}; Path=/; SameSite=Strict'"
            "+(window.location.protocol==='https:'?'; Secure':'');")


# ------------------------------------------------------------------ session user
def current_user(brand):
    if not brand.accounts_on:
        return None
    if "user" not in st.session_state:
        token = st.context.cookies.get(brand.cookie)
        st.session_state["user"] = accounts(brand).from_session(token)
        st.session_state["_token"] = token if st.session_state["user"] else None
    return st.session_state["user"]


def _signed_in(brand, user):
    token = accounts(brand).new_session(user["username"])
    st.session_state["user"], st.session_state["_token"] = user, token
    st.session_state["_cookie"] = (token, A.SESSION_DAYS * 86400)
    pref = (user.get("prefs") or {}).get("lang")
    if pref:
        st.session_state["_lang_next"] = pref  # applied by apply_pending_lang() before the language switch is drawn


def apply_pending_lang():
    """A language chosen at sign-in or on the profile is stored as pending, because the language switch (a widget)
    may already be drawn in that run. Call this first thing in the app, before anything uses the language."""
    if "_lang_next" in st.session_state:
        st.session_state["lang"] = st.session_state.pop("_lang_next")


def sign_out(brand):
    accounts(brand).end_session(st.session_state.get("_token"))
    st.session_state["user"], st.session_state["_token"] = None, None
    st.session_state["_cookie"] = ("", 0)


def first_name(user):
    name = (user.get("name") or "").strip()
    return name.split()[0] if name else user["username"]


def greeting(brand, user):
    hour = dt.datetime.now(tz=_tz()).hour
    part = (brand.tr("Good morning", "সুপ্রভাত") if 5 <= hour < 12 else
            brand.tr("Good afternoon", "শুভ অপরাহ্ন") if 12 <= hour < 17 else brand.tr("Good evening", "শুভ সন্ধ্যা"))
    return f"{part}, {first_name(user)}" if user else part


def _tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(st.context.timezone) if st.context.timezone else None
    except Exception:
        return None


# ------------------------------------------------------------------ sign-in dialog
def auth_dialog(brand, start="signin"):
    tr = brand.tr

    @st.dialog(tr("Welcome", "স্বাগতম"), width="small")
    def _dlg():
        st.caption(tr("Optional. Keeps only your name, role and preferences.",
                      "ঐচ্ছিক। শুধু আপনার নাম, ভূমিকা ও পছন্দ রাখে।"))
        names = [tr("Sign in", "সাইন ইন"), tr("Create account", "অ্যাকাউন্ট খুলুন")]
        mode = st.segmented_control(tr("Sign in or create an account", "সাইন ইন বা অ্যাকাউন্ট খুলুন"), names,
                                    default=names[0] if start == "signin" else names[1], key="_auth_mode",
                                    label_visibility="collapsed", width="stretch")
        acc = accounts(brand)
        if mode == names[1]:
            with st.form("signup", border=False):
                name = st.text_input(tr("Your name", "আপনার নাম"), placeholder=tr("e.g. Dr. Ayesha Rahman", "যেমন ডা. আয়েশা রহমান"))
                c1, c2 = st.columns(2)
                role = c1.selectbox(tr("Role", "ভূমিকা"), A.ROLES)
                specialty = c2.text_input(tr("Specialty (optional)", "বিশেষত্ব (ঐচ্ছিক)"),
                                          placeholder=tr("e.g. Internal medicine", "যেমন মেডিসিন"))
                username = st.text_input(tr("Username", "ইউজারনেম"), placeholder="e.g. arahman",
                                         help=tr("3 to 32 lowercase letters, digits, dot, dash or underscore.",
                                                 "৩-৩২টি ছোট হাতের অক্ষর, সংখ্যা, ডট, ড্যাশ বা আন্ডারস্কোর।"))
                pw = st.text_input(tr("Password", "পাসওয়ার্ড"), type="password",
                                   help=tr(f"At least {A.MIN_PASSWORD} characters.", f"অন্তত {A.MIN_PASSWORD} অক্ষর।"))
                pw2 = st.text_input(tr("Repeat password", "পাসওয়ার্ড আবার লিখুন"), type="password")
                go = st.form_submit_button(tr("Create account", "অ্যাকাউন্ট খুলুন"), type="primary", width="stretch")
            if go:
                if pw != pw2:
                    st.error(tr("The two passwords differ.", "দুটি পাসওয়ার্ড মেলেনি।"))
                else:
                    try:
                        user = acc.create(username, pw, name=name, role=role, specialty=specialty)
                    except A.AccountError as e:
                        st.error(str(e))
                    else:
                        _signed_in(brand, user)
                        st.session_state["_toast"] = tr(f"Account created. Welcome, {first_name(user)}.",
                                                        f"অ্যাকাউন্ট খোলা হয়েছে। স্বাগতম, {first_name(user)}।")
                        st.rerun()
        else:
            with st.form("signin", border=False):
                username = st.text_input(tr("Username", "ইউজারনেম"))
                pw = st.text_input(tr("Password", "পাসওয়ার্ড"), type="password")
                go = st.form_submit_button(tr("Sign in", "সাইন ইন"), type="primary", width="stretch")
            if go:
                try:
                    user = acc.verify(username, pw)
                except A.AccountError as e:
                    st.error(str(e))
                else:
                    if not user:
                        st.error(tr("That username and password do not match.", "ইউজারনেম ও পাসওয়ার্ড মেলেনি।"))
                    else:
                        _signed_in(brand, user)
                        st.session_state["_toast"] = tr(f"Signed in. Welcome back, {first_name(user)}.",
                                                        f"সাইন ইন হয়েছে। আবার স্বাগতম, {first_name(user)}।")
                        st.rerun()
    _dlg()


# ------------------------------------------------------------------ header
def _first_visit_tip(brand):
    """One short pointer to the guide, once per browser (a cookie remembers it)."""
    seen = st.context.cookies.get(brand.cookie + "_tip")
    if seen or st.session_state.get("_tip_shown"):
        return
    st.session_state["_tip_shown"] = True
    st.toast(brand.tr("New here? The ? button at the top right explains each page.",
                      "নতুন? ওপরের ডানদিকের ? বোতাম প্রতিটি পাতা বুঝিয়ে দেয়।"), icon=":material/help:")
    _script(_cookie_js(brand.cookie + "_tip", "1", 365 * 86400))


def header(brand, title, subtitle="", account_page=None, extra=None, guide=None, links=None):
    """One toolbar row: page title on the left; language (extra), guide, day/night and account on the right.

    guide: markdown shown in the ? popover (short steps for this page); subtitle is its first line.
    links: [(st.Page, label, icon)] shown under the guide, to move to another page from there.
    """
    tr = brand.tr
    theme_boot(brand)
    user = current_user(brand)
    ck = st.session_state.get("_cookie")  # re-sent on every run of this session, so a dropped script does no harm
    if ck:
        _script(_cookie_js(brand.cookie, *ck))
    toast = st.session_state.pop("_toast", None)
    if toast:
        st.toast(toast, icon=":material/check_circle:")
    elif guide:
        _first_visit_tip(brand)
    left, right = st.columns([1, 1], vertical_alignment="center")
    with left:
        greet = f'<div class="sh-greet">{esc(greeting(brand, user))}</div>' if user else ""
        st.markdown(f'{greet}<h1 class="sh-title">{esc(title)}</h1>', unsafe_allow_html=True)
    with right, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
        if extra:
            extra()
        if guide:
            # Labels of the guide and day/night buttons are hidden on screen by the app CSS (.st-key-sh_guide,
            # .st-key-_theme_btn) and still read by screen readers.
            with st.container(key="sh_guide", width="content"), \
                    st.popover(tr("Guide", "নির্দেশিকা"), icon=":material/help:", type="tertiary",
                               help=tr("Quick guide to this page", "এই পাতার সংক্ষিপ্ত নির্দেশিকা")):
                st.markdown(f"**{esc(title)}**")
                if subtitle:
                    st.caption(subtitle)
                st.markdown(guide)
                for page, label, icon in links or []:
                    st.page_link(page, label=label, icon=icon)
        dark = st.context.theme.type == "dark"
        if st.button(tr("Day colours", "দিনের রঙ") if dark else tr("Night colours", "রাতের রঙ"),
                     icon=":material/light_mode:" if dark else ":material/dark_mode:", key="_theme_btn",
                     type="tertiary",
                     help=tr("Day colours", "দিনের রঙ") if dark else tr("Night colours", "রাতের রঙ")):
            st.session_state["_theme_to"] = "Light" if dark else "Dark"
            _script(_theme_js(brand, st.session_state["_theme_to"]))
        if user:
            with st.popover(first_name(user), icon=":material/account_circle:"):
                st.markdown(f"**{esc(user.get('name') or user['username'])}**  \n"
                            f"{esc(user.get('role') or '')}"
                            + (f", {esc(user['specialty'])}" if user.get("specialty") else ""))
                st.caption(f"@{user['username']}")
                if account_page is not None and st.button(tr("Profile and settings", "প্রোফাইল ও সেটিংস"),
                                                          icon=":material/manage_accounts:", width="stretch"):
                    st.switch_page(account_page)
                if st.button(tr("Sign out", "সাইন আউট"), icon=":material/logout:", width="stretch"):
                    sign_out(brand)
                    st.session_state["_toast"] = tr("Signed out.", "সাইন আউট হয়েছে।")
                    st.rerun()
        elif brand.accounts_on and st.button(tr("Sign in", "সাইন ইন"), icon=":material/login:", type="primary",
                                             key="_signin_btn"):
            auth_dialog(brand)


# ------------------------------------------------------------------ account page
def account_page(brand, lang_options=None):
    tr = brand.tr
    user = current_user(brand)
    acc = accounts(brand)
    if not user:
        st.markdown(f"#### {tr('You are using the app as a guest', 'আপনি অতিথি হিসেবে ব্যবহার করছেন')}")
        st.write(tr("Everything works without an account. Create one to keep your name, role and preferences "
                    "across visits. The patient details and questions you enter are never saved.",
                    "অ্যাকাউন্ট ছাড়াই সব কাজ করে। নাম, ভূমিকা ও পছন্দ মনে রাখতে অ্যাকাউন্ট খুলুন। আপনার লেখা "
                    "রোগীর তথ্য বা প্রশ্ন কখনো সংরক্ষণ হয় না।"))
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button(tr("Sign in", "সাইন ইন"), icon=":material/login:", type="primary", width="stretch", key="_acc_in"):
            auth_dialog(brand, "signin")
        if c2.button(tr("Create account", "অ্যাকাউন্ট খুলুন"), icon=":material/person_add:", width="stretch",
                     key="_acc_up"):
            auth_dialog(brand, "signup")
        return
    with st.container(border=True):
        st.markdown(f"#### {tr('Profile', 'প্রোফাইল')}")
        with st.form("profile", border=False):
            name = st.text_input(tr("Name", "নাম"), value=user.get("name") or "")
            c1, c2 = st.columns(2)
            role = c1.selectbox(tr("Role", "ভূমিকা"), A.ROLES,
                                index=A.ROLES.index(user["role"]) if user.get("role") in A.ROLES else 0)
            specialty = c2.text_input(tr("Specialty", "বিশেষত্ব"), value=user.get("specialty") or "")
            workplace = st.text_input(tr("Workplace (optional)", "কর্মস্থল (ঐচ্ছিক)"), value=user.get("workplace") or "")
            prefs = dict(user.get("prefs") or {})
            if lang_options:
                cur = prefs.get("lang", lang_options[0])
                prefs["lang"] = st.radio(tr("Preferred language", "পছন্দের ভাষা"), lang_options, horizontal=True,
                                         index=lang_options.index(cur) if cur in lang_options else 0)
            if st.form_submit_button(tr("Save profile", "প্রোফাইল সংরক্ষণ"), type="primary"):
                try:
                    st.session_state["user"] = acc.update(user["username"], name=name, role=role, specialty=specialty,
                                                          workplace=workplace, prefs=prefs)
                except A.AccountError as e:
                    st.error(str(e))
                else:
                    if lang_options:
                        st.session_state["_lang_next"] = prefs["lang"]
                    st.session_state["_toast"] = tr("Profile saved.", "প্রোফাইল সংরক্ষিত।")
                    st.rerun()
        st.caption(tr(f"Username @{user['username']}, member since {user.get('created')}.",
                      f"ইউজারনেম @{user['username']}, সদস্য {user.get('created')} থেকে।"))
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown(f"#### {tr('Change password', 'পাসওয়ার্ড বদলান')}")
        with st.form("pw", border=False, clear_on_submit=True):
            old = st.text_input(tr("Current password", "বর্তমান পাসওয়ার্ড"), type="password")
            new = st.text_input(tr("New password", "নতুন পাসওয়ার্ড"), type="password")
            if st.form_submit_button(tr("Change password", "পাসওয়ার্ড বদলান")):
                try:
                    acc.change_password(user["username"], old, new)
                except A.AccountError as e:
                    st.error(str(e))
                else:
                    _signed_in(brand, acc.get(user["username"]))
                    st.success(tr("Password changed. Other devices were signed out.",
                                  "পাসওয়ার্ড বদলেছে। অন্য ডিভাইস থেকে সাইন আউট করা হয়েছে।"))
    with c2.container(border=True):
        st.markdown(f"#### {tr('Delete account', 'অ্যাকাউন্ট মুছুন')}")
        st.caption(tr("Removes your profile and signs you out everywhere. This cannot be undone.",
                      "আপনার প্রোফাইল মুছে সব জায়গা থেকে সাইন আউট করে। এটি ফেরানো যায় না।"))
        sure = st.checkbox(tr("I understand", "আমি বুঝেছি"), key="_del_ok")
        if st.button(tr("Delete my account", "আমার অ্যাকাউন্ট মুছুন"), icon=":material/delete:", disabled=not sure):
            acc.delete(user["username"])
            sign_out(brand)
            st.session_state["_toast"] = tr("Account deleted.", "অ্যাকাউন্ট মুছে ফেলা হয়েছে।")
            st.rerun()


# ------------------------------------------------------------------ footer
def footer(brand, lines):
    """First line always visible; the rest (sources, licences) folds under a small disclosure."""
    more = "".join(f"<p>{line}</p>" for line in lines[1:])
    fold = (f'<details><summary>{esc(brand.tr("Sources and licences", "উৎস ও লাইসেন্স"))}</summary>{more}</details>'
            if more else "")
    st.markdown(f'<footer class="sh-foot"><div class="sh-foot-row"><b>{esc(brand.name)}</b>'
                f'<span>{lines[0] if lines else esc(brand.tagline)}</span></div>{fold}</footer>',
                unsafe_allow_html=True)
