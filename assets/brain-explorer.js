/* The course's 3D brain: see brain-explorer.lua for the source form, and NEUR4001/_brain/build_atlas.py
   for the meshes. Loads three.js (jsDelivr, pinned) and the atlas only when a student opens a model. */
(function () {
  "use strict";
  const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.188.0/+esm";
  const CONTROLS_URL = "https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/controls/OrbitControls.js/+esm";
  const ROLE = { damaged: "#b3261e", network: "#1f6fb2", debated: "#c77700" };
  const PALETTE = ["#1f6fb2", "#c77700", "#2e7d4f", "#8e4ea8", "#b3261e", "#00838f", "#a05a2c", "#5c6bc0", "#7a7a00", "#c2477f"];
  const CORTEX = new Set(["frontal", "parietal", "temporal", "occipital", "limbic", "insula", "olfactory"]);
  const HIDDEN = new Set(["white", "ventricles"]);
  const REST = 0xd9cfc7;
  // camera direction in scene axes: x right (subject's), y up, z toward the back
  const VIEWS = { left: [-1, .12, 0], right: [1, .12, 0], front: [0, .1, -1], back: [0, .1, 1], above: [0, 1, .001], below: [0, -1, -.001] };
  let shared = null;

  const el = (tag, props, ...kids) => {
    const e = Object.assign(document.createElement(tag), props || {});
    e.append(...kids);
    return e;
  };

  function load(base) {
    if (!shared) {
      const get = async (url, how) => {
        const r = await fetch(url);
        if (!r.ok) throw new Error(url + ": " + r.status);
        return r[how]();
      };
      shared = Promise.all([import(THREE_URL), import(CONTROLS_URL), get(base + "atlas.json", "json"), get(base + "atlas.bin", "arrayBuffer")]);
      shared.catch(() => { shared = null; });
    }
    return shared;
  }

  // One structure's geometry for a side. MNI (x right, y front, z up) to scene (x, z, -y).
  function geometry(THREE, s, bin, mirror) {
    const q = new Int16Array(bin, s.v[0], s.v[1] * 3), f = new Uint16Array(bin, s.f[0], s.f[1] * 3);
    const p = new Float32Array(q.length), idx = new Uint16Array(f.length), sx = mirror ? -.01 : .01;
    for (let i = 0; i < q.length; i += 3) { p[i] = q[i] * sx; p[i + 1] = q[i + 2] * .01; p[i + 2] = -q[i + 1] * .01; }
    for (let i = 0; i < f.length; i += 3) { idx[i] = f[i]; idx[i + 1] = f[mirror ? i + 2 : i + 1]; idx[i + 2] = f[mirror ? i + 1 : i + 2]; }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    return g;
  }

  function start(root, THREE, OrbitControls, atlas, bin) {
    const d = root.dataset, stage = root.querySelector(".brain-stage");
    const byId = Object.fromEntries(atlas.structures.map(s => [s.id, s]));
    const comps = Object.fromEntries(atlas.composites.map(c => [c.id, c]));
    const paths = Object.fromEntries(atlas.pathways.map(p => [p.id, p]));
    const items = d.regions.trim().split(/\s+/).map((t, i) => {
      const [id, role] = t.split(":");
      const src = comps[id] || byId[id] || paths[id];
      return { id, role, name: src.name, path: paths[id] || null, parts: comps[id] ? comps[id].parts : paths[id] ? [] : [id],
               color: role ? ROLE[role] : PALETTE[i % PALETTE.length], on: true };
    });
    const state = { side: d.side || "both", explode: +(d.explode || 0), others: +(d.others || 14), labels: d.labels !== "no",
                    only: false, quiz: null };

    // ---- scene
    const view = el("div", { className: "brain-view" }), canvas = el("canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "3D brain model. The buttons below turn it, zoom and separate the parts; the list names its regions. The quiz needs a pointer.");
    const labels = el("div", { className: "brain-labels" });
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    labels.append(svg);
    const nameTag = el("div", { className: "brain-name" });
    const sideL = el("div", { className: "brain-side" }), sideR = el("div", { className: "brain-side" });
    sideL.style.left = sideR.style.right = ".6rem";
    view.append(canvas, labels, nameTag, sideL, sideR);
    stage.append(view);
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(30, 1, 10, 3000);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x9a938c, 2.1));
    const lamp = new THREE.DirectionalLight(0xffffff, 1.6);
    lamp.position.set(-60, 120, 80);
    camera.add(lamp);
    scene.add(camera);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = false;
    controls.minDistance = 60;
    controls.maxDistance = 1400;
    const center = new THREE.Vector3(0, 4, 20);

    // ---- meshes
    const groupC = {}, groupN = {};
    for (const s of atlas.structures) {
      const w = Math.max(s.mm3, 1), g = groupC[s.group] || (groupC[s.group] = [0, 0, 0]);
      for (let k = 0; k < 3; k++) g[k] += s.c[k] * w;
      groupN[s.group] = (groupN[s.group] || 0) + w;
    }
    const scenePoint = (c, sign) => new THREE.Vector3(c[0] * sign, c[2], -c[1]);
    const meshes = [];
    for (const s of atlas.structures) for (const sign of [1, -1]) {        // 1: the left side, as stored
      const m = new THREE.Mesh(geometry(THREE, s, bin, sign < 0), new THREE.MeshStandardMaterial({ roughness: .75, metalness: 0 }));
      const c = scenePoint(s.c, sign), g = scenePoint(groupC[s.group].map(x => x / groupN[s.group]), sign);
      m.userData = { s, side: sign > 0 ? "left" : "right", c,
                     out: g.clone().sub(center).multiplyScalar(.75).add(c.clone().sub(g).multiplyScalar(.3)) };
      meshes.push(m);
      scene.add(m);
    }
    const tubes = [];
    for (const it of items) if (it.path) for (const sign of [1, -1]) {
      const curve = new THREE.CatmullRomCurve3(it.path.points.map(p => scenePoint(p, sign)));
      const t = new THREE.Mesh(new THREE.TubeGeometry(curve, 80, 1.3, 10), new THREE.MeshStandardMaterial({ color: it.color, roughness: .6 }));
      t.userData = { item: it, side: sign > 0 ? "left" : "right", c: curve.getPoint(.5) };
      tubes.push(t);
      scene.add(t);
    }

    const itemOf = s => items.find(it => it.on && it.parts.includes(s.id));
    const sideOn = side => state.side === "both" || state.side === side;

    function paint() {
      const k = state.explode / 100, q = state.quiz;
      for (const m of meshes) {
        const { s, side, out } = m.userData, it = itemOf(s), mat = m.material;
        m.position.copy(out).multiplyScalar(k * 1.6);
        let alpha = it ? 1 : state.only ? 0 : state.others / 100;
        let color = it ? it.color : REST;
        if (!it && HIDDEN.has(s.group)) alpha = 0;
        if (q) {
          const deep = !CORTEX.has(q.target.group) && q.target.group !== "cerebellum";
          color = REST;
          alpha = HIDDEN.has(s.group) && !q.target.parts.includes(s.id) ? 0 : 1;
          if (deep && (CORTEX.has(s.group) || s.group === "cerebellum") && !q.target.parts.includes(s.id)) alpha = .07;
          if (q.shown && q.target.parts.includes(s.id)) color = "#2e7d4f";
          if (q.wrong === m) color = "#b3261e";
        }
        m.visible = sideOn(side) && alpha > .005;
        mat.color.set(color);
        const solid = alpha > .98;
        if (mat.transparent === solid) { mat.transparent = !solid; mat.needsUpdate = true; }
        mat.opacity = alpha;
        mat.depthWrite = solid;
        m.renderOrder = solid ? 0 : 1;
      }
      for (const t of tubes) t.visible = !q && k === 0 && t.userData.item.on && sideOn(t.userData.side);
      draw();
    }

    // ---- labels: in two columns at the edges, a line to each region
    let tags = [];
    // What the reader can see: each item drawn in a flat color of its own, small, and read back. A line ends on a visible
    // part of its region, and a region that others hide has no label.
    const flat = new Map(), idTarget = new THREE.WebGLRenderTarget(1, 1);
    function visible() {
      const w = Math.max(1, Math.round(view.clientWidth / 2)), h = Math.max(1, Math.round(view.clientHeight / 2));
      idTarget.setSize(w, h);
      const swapped = [], hidden = [];
      for (const m of [...meshes, ...tubes]) {
        if (!m.visible) continue;
        const it = m.userData.item || itemOf(m.userData.s);
        if (!it && m.material.transparent) { m.visible = false; hidden.push(m); continue; }     // seen through: it hides nothing
        const id = it ? 1 + 2 * items.indexOf(it) + (m.userData.side === "left" ? 0 : 1) : 0;
        if (!flat.has(id)) flat.set(id, new THREE.MeshBasicMaterial({ color: new THREE.Color(id / 255, 0, 0), toneMapped: false }));
        swapped.push([m, m.material]);
        m.material = flat.get(id);
      }
      renderer.setRenderTarget(idTarget);
      renderer.clear();
      renderer.render(scene, camera);
      const px = new Uint8Array(4 * w * h);
      renderer.readRenderTargetPixels(idTarget, 0, 0, w, h, px);
      renderer.setRenderTarget(null);
      for (const [m, mat] of swapped) m.material = mat;
      for (const m of hidden) m.visible = true;
      const spots = new Map(), at = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 0 : px[4 * (y * w + x)];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const id = at(x, y);
        if (!id) continue;
        if (!spots.has(id)) spots.set(id, []);
        const inside = [1, 2, 4].filter(r => at(x - r, y) === id && at(x + r, y) === id && at(x, y - r) === id && at(x, y + r) === id).length;
        spots.get(id).push([x, y, inside]);
      }
      return { spots, w, h };
    }
    function anchor(it, map) {
      const n = 1 + 2 * items.indexOf(it), a = map.spots.get(n) || [], b = map.spots.get(n + 1) || [];
      const pts = a.length >= b.length ? a : b;                          // the side that shows more
      if (pts.length < 12) return null;
      const cx = pts.reduce((t, p) => t + p[0], 0) / pts.length, cy = pts.reduce((t, p) => t + p[1], 0) / pts.length;
      const deep = pts.reduce((t, p) => Math.max(t, p[2]), 0);           // as far from the region's edge as it allows
      let best = null;
      for (const p of pts) {
        const d = Math.hypot(p[0] - cx, p[1] - cy);
        if (p[2] === deep && (!best || d < best.d)) best = { p, d };
      }
      return { x: (best.p[0] + .5) / map.w, y: 1 - (best.p[1] + .5) / map.h };
    }
    function layLabels() {
      for (const t of tags) t.remove();
      svg.replaceChildren();
      tags = [];
      if (!state.labels || state.quiz) return;
      const W = view.clientWidth, H = view.clientHeight, cols = { l: [], r: [] }, map = visible();
      for (const it of items) {
        if (!it.on) continue;
        const a = anchor(it, map);
        if (!a) continue;
        const at = { it, x: a.x * W, y: a.y * H };
        (at.x < W / 2 ? cols.l : cols.r).push(at);
      }
      while (cols.l.length - cols.r.length > 1) { cols.l.sort((a, b) => a.x - b.x); cols.r.push(cols.l.pop()); }
      while (cols.r.length - cols.l.length > 1) { cols.r.sort((a, b) => b.x - a.x); cols.l.push(cols.r.pop()); }
      for (const [key, col] of Object.entries(cols)) {
        col.sort((a, b) => a.y - b.y);
        const gap = 27, top = 30, low = H - 40;
        let y = top;
        for (const t of col) { t.ty = Math.max(t.y, y); y = t.ty + gap; }
        let over = low;
        for (const t of [...col].reverse()) { t.ty = Math.min(t.ty, over); over = t.ty - gap; }
        for (const t of col) {
          const tag = el("div", { className: "brain-label", textContent: t.it.name + (t.it.path ? " (schematic)" : "") + (t.it.role ? ": " + t.it.role : "") });
          tag.style.borderLeftColor = t.it.color;
          tag.style.top = t.ty - 11 + "px";
          tag.style[key === "l" ? "left" : "right"] = "8px";
          labels.append(tag);
          tags.push(tag);
          const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
          const x1 = key === "l" ? 8 + tag.offsetWidth : W - 8 - tag.offsetWidth;
          for (const [n, v] of [["x1", x1], ["y1", t.ty], ["x2", t.x], ["y2", t.y]]) line.setAttribute(n, v);
          svg.append(line);
        }
      }
    }

    let queued = false;
    function draw() {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        const w = view.clientWidth, h = view.clientHeight;
        if (!w || !h) return;
        const size = renderer.getSize(new THREE.Vector2());
        if (size.x !== w || size.y !== h) { renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
        camera.updateMatrixWorld();
        renderer.render(scene, camera);
        layLabels();
        // which of the subject's sides is on each edge of the picture
        const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
        const flat = Math.abs(right.x) > .5, r = right.x > 0;
        sideL.textContent = flat ? (r ? "Left side" : "Right side") : (right.z > 0 ? "Front" : "Back");
        sideR.textContent = flat ? (r ? "Right side" : "Left side") : (right.z > 0 ? "Back" : "Front");
        root.dataset.ready = "yes";
      });
    }
    controls.addEventListener("change", draw);
    new ResizeObserver(draw).observe(view);

    function look(name) {
      const v = new THREE.Vector3(...VIEWS[name]).normalize();
      const mid = center.clone();
      if (+d.zoom) {                                     // zoom=: nearer, and centered on the regions the view names
        const box = new THREE.Box3();
        for (const m of [...meshes, ...tubes]) if ((m.userData.item || itemOf(m.userData.s)) && sideOn(m.userData.side)) box.expandByObject(m);
        if (!box.isEmpty()) box.getCenter(mid);
      }
      controls.target.copy(mid);
      camera.position.copy(mid).addScaledVector(v, (400 + 4.2 * state.explode) / (+d.zoom || 1));
      controls.update();
      draw();
    }
    function turn(az, pol) {
      const o = camera.position.clone().sub(controls.target), s = new THREE.Spherical().setFromVector3(o);
      s.theta += az;
      s.phi = Math.min(Math.PI - .01, Math.max(.01, s.phi + pol));
      camera.position.copy(controls.target).add(o.setFromSpherical(s));
      controls.update();
      draw();
    }
    function zoom(f) {
      const o = camera.position.clone().sub(controls.target);
      o.setLength(Math.min(1400, Math.max(60, o.length() * f)));
      camera.position.copy(controls.target).add(o);
      controls.update();
      draw();
    }

    // ---- pointer: names on hover, answers on click
    const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
    function hit(ev) {
      const b = canvas.getBoundingClientRect();
      ptr.set((ev.clientX - b.left) / b.width * 2 - 1, 1 - (ev.clientY - b.top) / b.height * 2);
      ray.setFromCamera(ptr, camera);
      const found = ray.intersectObjects([...meshes, ...tubes].filter(m => m.visible), false).map(h => h.object);
      return found.find(m => !m.material.transparent) || (state.quiz ? null : found[0]) || null;
    }
    const title = m => m.userData.item ? m.userData.item.name + " (schematic)" : m.userData.s.name + ", " + m.userData.side;
    canvas.addEventListener("pointermove", ev => {
      if (ev.buttons || state.quiz) return;
      const m = hit(ev);
      nameTag.textContent = m ? title(m) : "";
    });
    canvas.addEventListener("pointerleave", () => { if (!state.quiz) nameTag.textContent = ""; });
    let down = null;
    canvas.addEventListener("pointerdown", ev => { down = [ev.clientX, ev.clientY]; });
    canvas.addEventListener("pointerup", ev => {
      if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 5) return;
      const m = hit(ev);
      if (state.quiz) { if (m) answer(m.userData.s.id, m); } else nameTag.textContent = m ? title(m) : "";
    });

    // ---- controls
    const button = (text, act, label) => {
      const b = el("button", { type: "button", textContent: text });
      if (label) b.setAttribute("aria-label", label);
      b.addEventListener("click", act);
      return b;
    };
    const toggle = (text, on, act) => {
      const b = button(text, () => { const v = b.getAttribute("aria-pressed") !== "true"; b.setAttribute("aria-pressed", v); act(v); });
      b.setAttribute("aria-pressed", on);
      return b;
    };
    const slider = (text, value, act) => {
      const i = el("input", { type: "range", min: 0, max: 100, value });
      i.addEventListener("input", () => act(+i.value));
      return el("label", {}, text, i);
    };
    const pick = (text, options, value, act) => {
      const s = el("select", {}, ...options.map(([v, t]) => el("option", { value: v, textContent: t })));
      s.value = value;
      s.addEventListener("change", () => act(s.value));
      return el("label", {}, text, s);
    };
    const views = pick("View", [["left", "from the left"], ["right", "from the right"], ["front", "from the front"], ["back", "from the back"],
                                ["above", "from above"], ["below", "from below"]], d.view || "left", look);
    const reset = button("Reset", () => look(views.querySelector("select").value));
    const bar1 = el("div", { className: "brain-bar" }, views,
      button("\u2190", () => turn(-.26, 0), "Turn left"), button("\u2192", () => turn(.26, 0), "Turn right"),
      button("\u2191", () => turn(0, -.26), "Tilt up"), button("\u2193", () => turn(0, .26), "Tilt down"),
      button("+", () => zoom(.85), "Zoom in"), button("\u2212", () => zoom(1.18), "Zoom out"), reset);
    const others = slider("Rest of the brain", state.others, v => { state.others = v; paint(); });
    const only = toggle("Only these regions", false, v => { state.only = v; paint(); });
    const labelsOn = toggle("Labels", state.labels, v => { state.labels = v; draw(); });
    const bar2 = el("div", { className: "brain-bar" }, labelsOn, only,
      pick("Side", [["both", "both"], ["left", "left"], ["right", "right"]], state.side, v => { state.side = v; paint(); }),
      slider("Separate the parts", state.explode, v => { zoom((400 + 4.2 * v) / (400 + 4.2 * state.explode)); state.explode = v; paint(); }), others);
    const list = el("ul", { className: "brain-list" });
    list.setAttribute("aria-label", "Regions in this view: press one to hide or show it");
    for (const it of items) {
      const b = toggle("", true, v => { it.on = v; paint(); });
      const dot = el("span", { className: "brain-dot" });
      dot.style.background = it.color;
      b.append(dot, it.name + (it.role ? " (" + it.role + ")" : "") + (it.path ? ", schematic" : ""));
      list.append(el("li", {}, b));
    }
    stage.append(bar1, bar2, list);

    // ---- quiz: find each region, by click or from the list of names
    const targets = items.filter(it => !it.path);
    if (d.quiz !== "no" && targets.length) {
      const box = el("div", { className: "brain-quiz", hidden: true });
      box.setAttribute("aria-live", "polite");
      let order = [], score = 0, at = 0;
      const quizButton = toggle("Quiz me", false, on => { on ? begin() : end(); });
      bar2.append(quizButton);
      stage.append(box);
      const ask = () => {
        const it = order[at], group = byId[it.parts[0]].group;
        state.quiz = { target: { ...it, group }, tries: 0, shown: false, wrong: null };
        nameTag.textContent = "";
        box.replaceChildren(el("p", {}, `${at + 1} of ${order.length}. Click on: `, el("strong", { textContent: it.name }), "."));
        paint();
      };
      const begin = () => { order = [...targets].sort(() => Math.random() - .5); score = at = 0; box.hidden = false; list.hidden = true; ask(); };
      const end = () => { state.quiz = null; box.hidden = true; list.hidden = false; paint(); };
      const next = () => {
        if (++at < order.length) return ask();
        state.quiz = null;
        list.hidden = false;
        box.replaceChildren(el("p", { textContent: `You found ${score} of ${order.length} on the first try.` }), button("Again", begin));
        paint();
      };
      var answer = (id, mesh) => {
        const q = state.quiz;
        if (q.shown) return;
        const right = q.target.parts.includes(id);
        q.tries++;
        q.wrong = right ? null : mesh;
        q.shown = right || q.tries === 2;
        if (right && q.tries === 1) score++;
        const text = right ? "Yes, that is it." : `That is the ${byId[id].name}.` + (q.shown ? ` The ${q.target.name} is now green.` : " Try once more.");
        box.append(el("p", { textContent: text }));
        if (q.shown) box.append(button(at + 1 < order.length ? "Next" : "Finish", next));
        paint();
      };
    }

    const credit = el("p", { className: "brain-credit" });
    credit.append("Model built for this course from the ", el("a", { href: "https://community.brain-map.org/t/allen-human-reference-atlas-3d-2020-new/405",
      textContent: "Allen Human Reference Atlas - 3D, 2020" }), " (Allen Institute for Brain Science, CC BY 4.0), smoothed and simplified. ",
      "It is an average brain with one side mirrored: real left and right sides differ. Do not use it for diagnosis.");
    stage.append(credit);
    root.brain = { look, state, paint, camera, meshes, turn };
    look(d.view || "left");
    paint();
  }

  document.querySelectorAll(".brain-explorer").forEach(root => {
    const open = root.querySelector(".brain-open"), b = open && open.querySelector("button");
    if (!b) return;
    b.addEventListener("click", async () => {
      b.disabled = true;
      b.textContent = "Loading the model...";
      try {
        const [THREE, oc, atlas, bin] = await load(root.dataset.assets);
        const stage = root.querySelector(".brain-stage");
        stage.replaceChildren();
        stage.hidden = false;
        start(root, THREE, oc.OrbitControls, atlas, bin);
        open.remove();
        root.querySelector(".brain-still").hidden = true;
      } catch (e) {
        console.error(e);
        root.querySelector(".brain-stage").hidden = true;
        b.disabled = false;
        b.textContent = "The model did not load. Try again";
      }
    });
  });
})();
