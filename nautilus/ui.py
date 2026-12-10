"""Shared look and feel: global CSS and small layout helpers.

Colours come from .streamlit/config.toml (light and dark variants). The CSS below only uses
theme-relative values (currentColor, color-mix) so it works in both.
"""
import html

import streamlit as st

_CSS = """
<style>
.block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }

/* Page header */
.nt-header { margin: 0 0 1.4rem 0; }
.nt-header .nt-eyebrow { font-size: .74rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
                         color: #0D9488; margin-bottom: .25rem; }
.nt-header h1 { font-size: 2rem; line-height: 1.15; font-weight: 700; letter-spacing: -.02em; margin: 0; padding: 0; }
.nt-header p { margin: .45rem 0 0 0; font-size: 1rem; max-width: 46rem;
               color: color-mix(in srgb, currentColor 68%, transparent); }

/* Cards: bordered containers and metrics get a soft lift */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"] {
    box-shadow: 0 1px 2px color-mix(in srgb, #0F172A 6%, transparent);
}
[data-testid="stMetricLabel"] p { font-size: .74rem; font-weight: 650; letter-spacing: .06em; text-transform: uppercase;
                                  color: color-mix(in srgb, currentColor 62%, transparent); }

/* Media */
[data-testid="stImage"] img, video { border-radius: 12px; }
/* The logo is dark artwork on a transparent background: give it a light tile so it reads in both themes */
[data-testid="stSidebarHeader"] img, [data-testid="stSidebarCollapsedControl"] img, .st-key-login_logo img {
    background: #EEF2F6; border-radius: 22%; }

/* Buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { font-weight: 600; }

/* Login */
.nt-login-title { text-align: center; margin: .6rem 0 0 0; padding: 0; font-size: 1.7rem; font-weight: 700;
                  letter-spacing: -.02em; }
.nt-login-sub { text-align: center; margin: .2rem 0 1.2rem 0; color: color-mix(in srgb, currentColor 65%, transparent); }

/* Quick-action cards */
.nt-action-title { font-weight: 650; font-size: 1.02rem; margin: 0 0 .15rem 0; }
.nt-action-text { font-size: .9rem; margin: 0 0 .5rem 0; color: color-mix(in srgb, currentColor 65%, transparent); }

/* Sidebar account block */
.nt-user { font-size: .85rem; color: color-mix(in srgb, currentColor 65%, transparent); margin-bottom: .3rem; }
.nt-user b { color: inherit; font-weight: 650; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    parts = ['<div class="nt-header">']
    if eyebrow:
        parts.append(f'<div class="nt-eyebrow">{html.escape(eyebrow)}</div>')
    parts.append(f"<h1>{html.escape(title)}</h1>")
    if subtitle:
        parts.append(f"<p>{html.escape(subtitle)}</p>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def flash(message: str, icon: str = ":material/check_circle:") -> None:
    """Queue a toast that survives the next st.rerun()."""
    st.session_state["_flash"] = (message, icon)


def show_flash() -> None:
    queued = st.session_state.pop("_flash", None)
    if queued:
        st.toast(queued[0], icon=queued[1])


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def accent() -> str:
    return "#14B8A6" if is_dark() else "#0D9488"
