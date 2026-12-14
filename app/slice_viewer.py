"""Side-by-side slice viewer (CCv2 component): mouse wheel / arrow keys / small slider step through z.

All slices of every panel are sent once as PNG data URLs, so stepping through slices happens entirely in the
browser. The current slice is synced back to Python (debounced) so that other parts of the app can follow it.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from typing import TypedDict

import numpy as np
import streamlit as st
from PIL import Image


class Panel(TypedDict):
    title: str  # shown above the image
    images: list[str]  # one PNG data URL per slice
    slice_captions: list[str] | None  # optional, one per slice (e.g. per-slice Dice)
    caption: str  # static caption below (e.g. case-level metrics)


def png_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_HTML = """
<div class="viewer" tabindex="0" title="Scroll or use the arrow keys to change the slice">
  <div class="bar">
    <span class="label"></span>
    <input class="slider" type="range" min="0" step="1" aria-label="Slice" />
    <span class="hint">scroll over the images · ↑/↓ after clicking</span>
  </div>
  <div class="row"></div>
</div>
"""

_CSS = """
.viewer { font-family: var(--st-font); color: var(--st-text-color); outline: none; }
.viewer:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 4px; border-radius: 4px; }
.bar { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.5rem; font-size: 0.9rem; }
.label { font-weight: 600; font-variant-numeric: tabular-nums; min-width: 7.5em; }
.slider { width: 10rem; accent-color: var(--st-primary-color); }
.hint { opacity: 0.55; font-size: 0.8rem; }
.row { display: flex; gap: 0.75rem; align-items: flex-start; }
.panel { flex: 1 1 0; min-width: 0; }
.panel img { width: 100%; display: block; border-radius: 4px; user-select: none; -webkit-user-drag: none; }
.title, .cap, .scap { font-size: 0.8rem; opacity: 0.7; margin: 0.15rem 0; overflow-wrap: anywhere; }
.title { opacity: 0.9; }
"""

_JS = """
const STATE = new WeakMap()

export default function (component) {
  const { data, parentElement, setStateValue } = component
  const root = parentElement.querySelector(".viewer")
  const row = parentElement.querySelector(".row")
  const label = parentElement.querySelector(".label")
  const slider = parentElement.querySelector(".slider")
  if (!root || !row || !data) return

  const nz = data.n_z
  const clamp = (z) => Math.max(0, Math.min(nz - 1, z))
  let s = STATE.get(parentElement)
  if (!s || s.uid !== data.uid) {
    if (s) clearTimeout(s.timer)
    s = { uid: data.uid, z: clamp(data.z), sent: data.z, sig: null, acc: 0, timer: null }
    STATE.set(parentElement, s)
  }
  s.z = clamp(s.z)

  if (s.sig !== data.sig) {  // (re)build panels only when the images changed
    s.sig = data.sig
    row.replaceChildren()
    s.els = data.panels.map((p) => {
      const div = document.createElement("div")
      div.className = "panel"
      const title = document.createElement("div")
      title.className = "title"
      title.textContent = p.title
      const img = document.createElement("img")
      img.alt = p.title
      img.draggable = false
      const scap = document.createElement("div")
      scap.className = "scap"
      const cap = document.createElement("div")
      cap.className = "cap"
      cap.textContent = p.caption || ""
      div.append(title, img, scap, cap)
      row.append(div)
      return { img, scap, p }
    })
  }

  const show = () => {
    label.textContent = `Slice ${s.z} / ${nz - 1}`
    slider.max = String(nz - 1)
    slider.value = String(s.z)
    for (const { img, scap, p } of s.els) {
      img.src = p.images[s.z]
      scap.textContent = p.slice_captions ? p.slice_captions[s.z] : ""
    }
  }
  const sync = () => {  // debounced: one rerun after the user stops scrolling
    clearTimeout(s.timer)
    s.timer = setTimeout(() => {
      if (s.z !== s.sent) {
        s.sent = s.z
        setStateValue("z", s.z)
      }
    }, 350)
  }
  const go = (z) => {
    z = clamp(z)
    if (z === s.z) return
    s.z = z
    show()
    sync()
  }

  // onwheel on an element is not passive, so preventDefault keeps the page from scrolling
  root.onwheel = (e) => {
    e.preventDefault()
    const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY
    s.acc += dy
    if (Math.abs(s.acc) >= 50) {  // a mouse notch is one step; trackpad deltas accumulate
      go(s.z + Math.sign(s.acc))
      s.acc = 0
    }
  }
  root.onkeydown = (e) => {
    const step = { ArrowUp: 1, ArrowRight: 1, PageUp: 1, ArrowDown: -1, ArrowLeft: -1, PageDown: -1 }[e.key]
    if (e.target === slider || step === undefined) return  // the slider handles its own keys
    e.preventDefault()
    go(s.z + step)
  }
  root.onpointerdown = (e) => { if (e.target !== slider) root.focus({ preventScroll: true }) }
  slider.oninput = () => go(Number(slider.value))

  show()
  return () => clearTimeout(s.timer)
}
"""

_COMPONENT = st.components.v2.component("hmx_slice_viewer", html=_HTML, css=_CSS, js=_JS)


def slice_viewer(panels: list[Panel], *, n_z: int, key: str) -> int:
    """Render the panels side by side and return the current slice index (synced from the browser)."""
    state = st.session_state.get(key, {})
    z = state.get("z") if hasattr(state, "get") else None
    z = n_z // 2 if z is None else min(max(int(z), 0), n_z - 1)
    sig = hashlib.sha1(json.dumps(panels).encode()).hexdigest()
    result = _COMPONENT(
        key=key,
        data={"panels": panels, "n_z": n_z, "z": z, "uid": key, "sig": sig},
        default={"z": z},
        on_z_change=lambda: None,
    )
    rz = result.z
    return z if rz is None else min(max(int(rz), 0), n_z - 1)
