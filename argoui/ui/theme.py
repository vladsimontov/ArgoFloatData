"""Look and feel: the theme-matched chart palette, a little CSS, and two
browser fixes the app injects into the page."""

import streamlit as st

from ..charts.style import DARK, LIGHT

_CSS = """
<style>
  .block-container {padding-top: 2rem;}
  [data-testid="stMetricValue"] {font-size: 1.1rem;}
  .stDataFrame {font-size: 0.9rem;}
  [data-testid="stMarkdownContainer"] p,
  [data-testid="stMarkdownContainer"] li {font-size: 1.06rem;}
  [data-testid="stWidgetLabel"] p {font-size: 1.04rem;}
  [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
      font-size: 1.0rem;}
  /* the per-float section selector reads as the page's tab row */
  .st-key-float_tab [data-testid="stButtonGroup"] button p {
      font-size: 1.08rem; font-weight: 600;}
</style>
"""

# 1) no browser autocorrect/capitalize/spellcheck on text inputs, so serial
#    numbers (P41308-22EU002) and WMOs are not mangled;
# 2) Ctrl/Cmd shortcuts go to the browser (copy, paste, select all) instead of
#    Streamlit's single-key hotkeys, which otherwise hijack Ctrl+C;
# 3) GoatCounter visit counting (cookieless; dashboard at argofloat.goatcounter.com).
#    The app is one page that changes its URL, so it counts each new page or float
#    rather than only the first load. It skips localhost, so local runs are not counted.
_JS = """
<script>
const win = window.parent, doc = win.document;
function noAutocorrect(){
  doc.querySelectorAll('input[type="text"], input:not([type]), textarea').forEach(el => {
    el.setAttribute('autocorrect', 'off');
    el.setAttribute('autocapitalize', 'off');
    el.setAttribute('autocomplete', 'off');
    el.setAttribute('spellcheck', 'false');
  });
}
noAutocorrect();
new MutationObserver(noAutocorrect).observe(doc.body, {childList: true, subtree: true});
win.addEventListener('keydown', function(e){
  if (e.ctrlKey || e.metaKey) e.stopImmediatePropagation();
}, true);
if (!win.__argoCount) {
  win.__argoCount = true;
  let last = null;
  function track(){
    const gc = win.goatcounter;
    if (!gc || !gc.count) return;
    const u = new URL(win.location.href);
    let path = u.pathname.replace(/^\\/~\\/\\+/, '') || '/';
    const wmo = u.searchParams.get('wmo');
    if (wmo) path += '?wmo=' + wmo;
    if (path === last) return;
    last = path;
    gc.count({path: path, title: doc.title});
  }
  win.goatcounter = {no_onload: true, allow_frame: true};
  const s = doc.createElement('script');
  s.async = true;
  s.src = 'https://gc.zgo.at/count.js';
  s.setAttribute('data-goatcounter', 'https://argofloat.goatcounter.com/count');
  s.onload = track;
  doc.head.appendChild(s);
  setInterval(track, 2000);
}
</script>
"""


def install():
    st.markdown(_CSS, unsafe_allow_html=True)
    st.iframe(_JS, height=1)


def palette():
    """Chart colors matched to the viewer's light or dark theme."""
    thm = getattr(getattr(st, "context", None), "theme", None)
    return DARK if getattr(thm, "type", None) == "dark" else LIGHT


def scroll_to(selectors, token, tries=15):
    """Smoothly scroll the first element matching a CSS selector into view.
    `token` is embedded so the script re-executes only when it changes.
    Content above the target (the deck.gl map) can mount after the jump and
    push it down, so the scroll settles again shortly after, unless the user
    has started scrolling by then."""
    sel = ", ".join(selectors).replace('"', '\\"')
    st.iframe(f"""
    <script>
    const _t = "{token}";
    const win = window.parent, d = win.document;
    let touched = false;
    const mark = function() {{ touched = true; }};
    ['wheel', 'touchmove', 'keydown', 'mousedown'].forEach(function(ev) {{
      win.addEventListener(ev, mark, {{once: true, passive: true}});
    }});
    function go(n) {{
      const el = d.querySelector("{sel}");
      if (!el) {{
        if (n > 0) setTimeout(function() {{ go(n - 1); }}, 200);
        return;
      }}
      el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
      [900, 2000].forEach(function(t) {{
        setTimeout(function() {{
          if (!touched && Math.abs(el.getBoundingClientRect().top) > 48)
            el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
        }}, t);
      }});
    }}
    go({tries});
    </script>
    """, height=1)


def chart(fig, **kwargs):
    """Show a figure with its title as text above it rather than inside the
    plot, where the plotly toolbar sits on top of it on narrow (phone) screens."""
    title = fig.layout.title.text
    if title:
        fig.update_layout(title_text="", margin=dict(t=36))   # room for the toolbar
        st.markdown(f"**{title}**")
    st.plotly_chart(fig, width="stretch", **kwargs)
