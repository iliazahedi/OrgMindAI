"""Shared look of the web interface and the admin panel (right-to-left, Persian-friendly)."""

FONT_STACK = '"Vazirmatn", "Segoe UI", Tahoma, "Noto Sans Arabic", sans-serif'

CSS = f"""
<style>
[data-testid="stAppViewContainer"] {{ font-family: {FONT_STACK}; }}
[data-testid="stMainBlockContainer"], [data-testid="stSidebar"] {{ direction: rtl; text-align: right; }}
textarea, input {{ direction: rtl; text-align: right; }}
code, pre {{ direction: ltr; text-align: left; }}
mark {{ background: #fde68a; color: inherit; padding: 0 2px; border-radius: 3px; }}
ins {{ background: #bbf7d0; color: inherit; text-decoration: none; padding: 0 2px; border-radius: 3px; }}
del {{ background: #fecaca; color: inherit; padding: 0 2px; border-radius: 3px; }}
.orgmind-excerpt {{ direction: rtl; text-align: right; line-height: 2; }}

.om-hero {{ background: linear-gradient(135deg, #0f766e 0%, #115e59 55%, #134e4a 100%); color: #fff;
    border-radius: 16px; padding: 18px 24px; margin-bottom: 14px; box-shadow: 0 6px 18px rgba(15,118,110,.18); }}
.om-hero h1 {{ margin: 0; padding: 0; font-size: 1.7rem; color: #fff; }}
.om-hero p {{ margin: 4px 0 10px 0; opacity: .92; }}
.om-chip {{ display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
    padding: 2px 12px; margin: 0 0 0 8px; font-size: .82rem; }}
.om-chip.bad {{ background: #b91c1c; }}
.om-chip.ok {{ background: #15803d; }}
.om-step {{ border: 1px solid #d5e3e0; border-radius: 12px; padding: 14px 16px; background: #f6fbfa; height: 100%; }}
.om-step b {{ color: #0f766e; }}

.om-card {{ border: 1px solid #d5e3e0; border-radius: 14px; padding: 14px 18px; background: #f9fcfb; margin: 8px 0; }}
.om-card h4 {{ margin: 0 0 6px 0; color: #0f766e; }}
.om-secret {{ border: 2px dashed #0f766e; border-radius: 14px; padding: 12px 18px; background: #ecfdf5; margin: 10px 0; }}
.om-bar {{ background: #e5efed; border-radius: 999px; height: 10px; overflow: hidden; margin: 4px 0 2px 0; }}
.om-bar > span {{ display: block; height: 100%; background: #0f766e; border-radius: 999px; }}
.om-bar.warn > span {{ background: #f59e0b; }}
.om-bar.full > span {{ background: #dc2626; }}
.om-muted {{ color: #64748b; font-size: .85rem; }}

.om-q {{ background: #e6f4f1; border-radius: 14px 14px 14px 4px; padding: 10px 16px; margin: 10px 0 4px 0; }}
.om-a {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px 14px 4px 14px;
    padding: 10px 16px; margin: 4px 0 10px 0; line-height: 2; }}
.om-q b, .om-a b {{ color: #0f766e; }}
</style>
"""


def usage_bar(used: int, limit: int) -> str:
    """A small progress bar as HTML; ``limit`` 0 means unlimited (no bar)."""
    if not limit:
        return f'<div class="om-muted">{used} پرسش — بدون سقف</div>'
    percent = min(100, round(used * 100 / limit))
    css = "full" if used >= limit else ("warn" if percent >= 80 else "")
    return (f'<div class="om-bar {css}"><span style="width:{percent}%"></span></div>'
            f'<div class="om-muted">{used} از {limit}</div>')
