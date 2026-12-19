// Endless procedural city for the sim side of the demo. Everything is a function
// of the block coordinates, so the same drive always renders the same frames.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

THREE.ColorManagement.enabled = false; // the hex values below are the pixels we want

const PITCH = 96;      // distance between road centres (m)
const ROAD = 16;       // road width, kerb to kerb
const WALK = 4;        // sidewalk width
const LANE = 3;        // lane centre offset from the road centre
const VIEW = 2;        // blocks kept around the car in each direction

// [segmentation, sim view] colour per class. The model borrows the segmentation
// colours (magenta sidewalks come out pink), so they are plausible real ones.
const CLASSES = {
  road: ['#3f4043', '#5b5f66'], walk: ['#a8a299', '#8d9096'], building: ['#8a6a55', '#a7abb3'],
  tree: ['#4e7a35', '#7c8f79'], pole: ['#6f7478', '#6d7178'], mark: ['#ffffff', '#d9dce1'],
  // Whatever is left blank here, the model invents, differently from frame to frame.
  window: ['#34424f', '#6b7380'], lit: ['#34424f', '#6b7380'], shop: ['#26303a', '#5c646f'], glass: ['#171b20', '#4f565f'], tyre: ['#0f1113', '#33373d'],
  silver: ['#dfe3e7', '#d3d6db'], black: ['#23262b', '#7d828b'], red: ['#8f1d1f', '#a9adb5'], blue: ['#20406f', '#9499a2'], white: ['#f4f5f6', '#e4e7eb'],
};
const PAINT = ['silver', 'black', 'white', 'blue', 'silver', 'red', 'black'];

// Segmentation colours for other light and weather; a class left out keeps its colour above.
export const PALETTES = {
  Night: { sky: '#090d1a', road: '#1b1c20', walk: '#47433d', building: '#33281f', tree: '#18260f', pole: '#34373c', mark: '#b5b3a8',
    window: '#12161c', lit: '#e0a850', shop: '#d9b878', glass: '#0b0d10', silver: '#6d7178', black: '#0e1013', red: '#3d0e0f', blue: '#101f36', white: '#85888c' },
  Rain: { sky: '#7a8087', road: '#1f2328', walk: '#55585c', building: '#63503f', tree: '#36502a', mark: '#c5cbd0', window: '#2b353f', lit: '#c99f5c', shop: '#b08d58', silver: '#a9aeb4', white: '#c3c8cd' },
  Snow: { sky: '#dde2e8', road: '#a3a7ab', walk: '#f3f6f9', building: '#836a5b', tree: '#5f6b58', window: '#4a5866', lit: '#4a5866', shop: '#3a4652' },
};

export function hash(...v) {
  let h = 2166136261;
  for (const x of v) { h ^= (x | 0) + 0x9e3779b9; h = Math.imul(h ^ (h >>> 15), 16777619); }
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

const flat = (g) => (g.index ? g.toNonIndexed() : g);
const box = (w, h, d, x = 0, y = 0, z = 0) => new THREE.BoxGeometry(w, h, d).translate(x, y + h / 2, z);

// Car parts by class: body, glass, tyre. Faces +x.
function carGeometry() {
  const side = (points, depth) => new THREE.ExtrudeGeometry(new THREE.Shape(points.map(([x, y]) => new THREE.Vector2(x, y))), { depth, bevelEnabled: false }).translate(0, 0, -depth / 2);
  const body = side([[-2.2, 0.35], [2.2, 0.35], [2.25, 0.75], [1.2, 0.95], [0.5, 1.45], [-1.1, 1.47], [-1.9, 1.0], [-2.25, 0.95]], 1.8);
  const pane = (x0, y0, x1, y1) => new THREE.BoxGeometry(Math.hypot(x1 - x0, y1 - y0) * 0.86, 0.05, 1.5).rotateZ(Math.atan2(y1 - y0, x1 - x0)).translate((x0 + x1) / 2, (y0 + y1) / 2, 0);
  const glass = [side([[0.98, 0.99], [0.44, 1.38], [-0.28, 1.39], [-0.28, 0.99]], 1.84), side([[-0.38, 0.99], [-0.38, 1.39], [-1.02, 1.39], [-1.6, 1.02]], 1.84), pane(1.2, 0.95, 0.5, 1.45), pane(-1.9, 1.0, -1.1, 1.47)];
  const tyre = [];
  for (const x of [-1.35, 1.35]) for (const z of [-0.8, 0.8]) tyre.push(new THREE.CylinderGeometry(0.34, 0.34, 0.26, 14).rotateX(Math.PI / 2).translate(x, 0.34, z).toNonIndexed());
  return { body: flat(body), glass: mergeGeometries(glass.map(flat)), tyre: mergeGeometries(tyre) };
}

// Flat panels facing out of a wall, written straight into one buffer: a block has thousands.
class Panels {
  constructor() { this.position = []; this.normal = []; }
  add(cx, y, cz, nx, nz, half, height) { // centre of the bottom edge, outward normal
    const ax = -nz * half, az = nx * half, a = [cx - ax, y, cz - az], b = [cx + ax, y, cz + az], c = [cx + ax, y + height, cz + az], d = [cx - ax, y + height, cz - az];
    this.position.push(...b, ...a, ...d, ...b, ...d, ...c);
    for (let k = 0; k < 6; k++) this.normal.push(nx, 0, nz);
  }
  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.position, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.normal, 3));
    return g;
  }
}

function treeGeometry() {
  const g = [new THREE.CylinderGeometry(0.14, 0.2, 2.6, 7).translate(0, 1.3, 0).toNonIndexed()];
  for (const [x, y, z, r] of [[0, 4.1, 0, 1.7], [0.9, 3.5, 0.5, 1.2], [-0.8, 3.6, -0.6, 1.3], [0.2, 5.1, -0.3, 1.1]])
    g.push(flat(new THREE.IcosahedronGeometry(r, 2).translate(x, y, z)));
  return mergeGeometries(g);
}

function lampGeometry() {
  return mergeGeometries([
    new THREE.CylinderGeometry(0.07, 0.11, 7, 8).translate(0, 3.5, 0).toNonIndexed(),
    box(1.8, 0.08, 0.1, 0.9, 6.9).toNonIndexed(), box(0.6, 0.12, 0.25, 1.7, 6.8).toNonIndexed(),
  ]);
}

export const depthMaterial = new THREE.ShaderMaterial({
  // Inverse depth, near = white, sky = black, like the model's sample controls.
  uniforms: { near: { value: 4.0 } },
  vertexShader: 'varying float z; void main(){ vec4 p = modelViewMatrix * vec4(position,1.); z = -p.z; gl_Position = projectionMatrix * p; }',
  fragmentShader: 'uniform float near; varying float z; void main(){ gl_FragColor = vec4(vec3(clamp(near / z, 0., 1.)), 1.); }',
  side: THREE.DoubleSide,
});

export class City {
  constructor(renderer, width, height) {
    this.renderer = renderer;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, width / height, 0.3, 400);
    this.camera.rotation.order = 'YXZ';
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x777788, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(40, 80, 30);
    this.scene.add(sun);
    this.geo = { car: carGeometry(), tree: treeGeometry(), lamp: lampGeometry() };
    this.mat = {};
    for (const [name, [seg, sim]] of Object.entries(CLASSES))
      this.mat[name] = { seg: new THREE.MeshBasicMaterial({ color: seg, side: THREE.DoubleSide }), sim: new THREE.MeshLambertMaterial({ color: sim, side: THREE.DoubleSide }) };
    this.blocks = new Map();
    this.traffic = [];
    for (let i = 0; i < 14; i++) {
      const car = new THREE.Group();
      car.add(this.mesh(this.geo.car.body, PAINT[(3 * i) % PAINT.length]), this.mesh(this.geo.car.glass, 'glass'), this.mesh(this.geo.car.tyre, 'tyre'));
      this.traffic.push(car);
      this.scene.add(car);
    }
    const ground = this.mesh(new THREE.PlaneGeometry(1200, 1200).rotateX(-Math.PI / 2), 'road');
    this.ground = ground;
    this.scene.add(ground);
    this.background = { sim: new THREE.Color('#cfd6df'), seg: new THREE.Color('#a9cbe8'), depth: new THREE.Color('#000000') };
  }

  // detail 0: facades and cars are single flat colours; 1: every window and car part shows.
  setPalette(colours = {}, detail = 1) {
    const of = (name) => new THREE.Color(colours[name] ?? CLASSES[name][0]), car = of('silver').lerp(of('black'), 0.15);
    const plain = { window: of('building'), lit: of('building'), shop: of('building') };
    for (const name of ['glass', 'tyre', 'silver', 'black', 'red', 'blue', 'white']) plain[name] = car;
    for (const name of Object.keys(CLASSES)) this.mat[name].seg.color.copy((plain[name] ?? of(name)).clone().lerp(of(name), detail));
    this.background.seg.set(colours.sky ?? '#a9cbe8');
  }

  mesh(geometry, cls) {
    const m = new THREE.Mesh(geometry, this.mat[cls].sim);
    m.userData.cls = cls;
    return m;
  }

  // Block (i, j) fills the area between roads x = i*P, (i+1)*P and z = j*P, (j+1)*P.
  buildBlock(i, j) {
    const g = new THREE.Group();
    const inner = PITCH - ROAD;
    g.position.set((i + 0.5) * PITCH, 0, (j + 0.5) * PITCH);
    const parts = { walk: [box(inner, 0.16, inner)], building: [], tree: [], pole: [], mark: [] };
    const panels = { window: new Panels(), lit: new Panels(), shop: new Panels() };
    const add = (cls, g) => (parts[cls] ??= []).push(g);
    const lots = 3, side = (inner - 2 * WALK) / lots;
    for (let a = 0; a < lots; a++) for (let b = 0; b < lots; b++) {
      if (a === 1 && b === 1) continue;
      const r = (k) => hash(i, j, a * 3 + b, k);
      const x = (a - 1) * side, z = (b - 1) * side, h = 8 + 34 * r(1) ** 2;
      const w = side - (r(2) < 0.25 ? 5 : 0.6), d = side - (r(3) < 0.25 ? 5 : 0.6);
      parts.building.push(box(w, h, d, x, 0.16, z));
      // Ledges, cornice and roof box give the facades some relief in depth.
      for (let y = 4; y < h - 1; y += 3.6) parts.building.push(box(w + 0.5, 0.3, d + 0.5, x, y, z));
      for (let c = -0.5; c <= 0.51; c += 0.2) {
        parts.building.push(box(0.5, h, d + 0.5, x + c * (w - 0.5), 0.16, z), box(w + 0.5, h, 0.5, x, 0.16, z + c * (d - 0.5)));
      }
      // Two windows per floor between the pilasters, shop fronts at street level.
      for (const [nx, nz, out, len] of [[1, 0, w / 2, d], [-1, 0, w / 2, d], [0, 1, d / 2, w], [0, -1, d / 2, w]]) for (let c = 0; c < 5; c++) {
        const span = (len - 0.5) / 5, mid = -len / 2 + 0.25 + (c + 0.5) * span, at = (o) => [x + nx * (out + 0.03) - nz * o, z + nz * (out + 0.03) + nx * o];
        const [sx, sz] = at(mid);
        panels.shop.add(sx, 0.75, sz, nx, nz, span / 2 - 0.55, 2.6);
        for (let y = 4, f = 0; y + 3 < h; y += 3.6, f++) for (const s of [-1, 1]) {
          const [px, pz] = at(mid + (s * span) / 4.4);
          panels[hash(i, j, a * 3 + b, f * 64 + c * 8 + (nx + 1) * 2 + nz + 1, s) < 0.35 ? 'lit' : 'window'].add(px, y + 0.85, pz, nx, nz, span * 0.15, 2);
        }
      }
      parts.building.push(box(w + 1, 0.7, d + 1, x, h, z), box(w * 0.3, 2.4, d * 0.3, x + w * 0.15, h + 0.7, z));
    }
    const edge = inner / 2;
    for (let s = 0; s < 4; s++) {
      const turn = (geo, along, out, spin = 0) => geo.clone().rotateY(spin).translate(along, 0, out).rotateY((s * Math.PI) / 2);
      for (let k = 0; k < 6; k++) {
        const along = -edge + 8 + k * ((inner - 16) / 5), r = hash(i, j, 50 + s, k);
        if (k % 2) parts.pole.push(turn(this.geo.lamp, along, edge - 0.6, -Math.PI / 2));
        else if (r < 0.8) {
          const t = this.geo.tree.clone().scale(0.8 + 0.5 * r, 0.8 + 0.5 * r, 0.8 + 0.5 * r);
          parts.tree.push(turn(t, along, edge - 1.1, r * 6));
        }
        if (hash(i, j, 60 + s, k) < 0.6 && k < 5) {
          add(PAINT[Math.floor(hash(i, j, 70 + s, k) * PAINT.length)], turn(this.geo.car.body, along + 5, edge + 1.15, 0));
          for (const cls of ['glass', 'tyre']) add(cls, turn(this.geo.car[cls], along + 5, edge + 1.15, 0));
        }
      }
    }
    // Lane dashes on the two roads this block owns (its -x and -z sides).
    for (let k = -edge + 6; k < edge - 4; k += 8) {
      parts.mark.push(box(0.15, 0.012, 3, -PITCH / 2, 0, k), box(3, 0.012, 0.15, k, 0, -PITCH / 2));
    }
    // Parking-lane lines, stop lines and crossings: on bare asphalt the model paints its own.
    const stretch = 2 * (edge - 7);
    for (const side of [-1, 1]) {
      parts.mark.push(box(0.14, 0.012, stretch, -PITCH / 2 + side * 5.7, 0, 0), box(stretch, 0.012, 0.14, 0, 0, -PITCH / 2 + side * 5.7));
      for (let k = -6.9; k <= 6.91; k += 1.15) {
        parts.mark.push(box(0.55, 0.012, 2.8, -PITCH / 2 + k, 0, side * (edge - 2.4)), box(2.8, 0.012, 0.55, side * (edge - 2.4), 0, -PITCH / 2 + k));
      }
      parts.mark.push(box(5.4, 0.012, 0.4, -PITCH / 2 + side * 2.85, 0, side * (edge - 5.2)), box(0.4, 0.012, 5.4, side * (edge - 5.2), 0, -PITCH / 2 - side * 2.85));
    }
    for (const [cls, list] of Object.entries(parts)) {
      if (list.length) g.add(this.mesh(mergeGeometries(list.map(flat)), cls));
    }
    for (const [cls, p] of Object.entries(panels)) if (p.position.length) g.add(this.mesh(p.geometry(), cls));
    return g;
  }

  update(pose, time) {
    const { x, z, yaw } = pose;
    const ci = Math.floor(x / PITCH), cj = Math.floor(z / PITCH), keep = new Set();
    for (let i = ci - VIEW; i <= ci + VIEW; i++) for (let j = cj - VIEW; j <= cj + VIEW; j++) {
      const key = `${i},${j}`;
      keep.add(key);
      if (!this.blocks.has(key)) {
        const b = this.buildBlock(i, j);
        this.blocks.set(key, b);
        this.scene.add(b);
      }
    }
    for (const [key, b] of this.blocks) if (!keep.has(key)) {
      this.scene.remove(b);
      b.children.forEach((m) => m.geometry.dispose());
      this.blocks.delete(key);
    }
    this.ground.position.set(x, 0, z);
    // Oncoming traffic on the nearest road along the car's heading.
    const alongZ = Math.abs(Math.cos(yaw)) > Math.SQRT1_2;
    const dir = alongZ ? Math.sign(Math.cos(yaw)) : Math.sign(Math.sin(yaw)); // +1: heading -z or -x
    const road = Math.round((alongZ ? x : z) / PITCH), span = 420, speed = 9;
    this.traffic.forEach((car, n) => {
      const start = n * (span / this.traffic.length) + 14 * hash(road, alongZ ? 1 : 2, n);
      const here = alongZ ? z : x;
      const s = start + dir * speed * time;
      const p = here + ((((s - here + span / 2) % span) + span) % span) - span / 2;
      // Drive on the right: oncoming cars are on the far side of the centre line.
      if (alongZ) { car.position.set(road * PITCH - dir * LANE, 0, p); car.rotation.y = dir > 0 ? -Math.PI / 2 : Math.PI / 2; }
      else { car.position.set(p, 0, road * PITCH + dir * LANE); car.rotation.y = dir > 0 ? 0 : Math.PI; }
    });
    this.camera.position.set(x, 1.5, z);
    this.camera.rotation.set(-0.035, yaw, 0);
  }

  render(kind) {
    this.scene.background = this.background[kind];
    this.scene.overrideMaterial = kind === 'depth' ? depthMaterial : null;
    if (kind !== 'depth') this.scene.traverse((m) => { if (m.userData.cls) m.material = this.mat[m.userData.cls][kind]; });
    if (kind === 'depth') depthMaterial.uniforms.near.value = 4;
    this.renderer.render(this.scene, this.camera);
  }
}

// Scripted drive: straight on, then a right turn, then straight again.
export function scriptedPose(t, speed = 10) {
  const R = 7, z0 = -40, z1 = -PITCH + LANE + R, straight = z0 - z1, arc = (Math.PI / 2) * R;
  const s = speed * t;
  if (s < straight) return { x: LANE, z: z0 - s, yaw: 0 };
  if (s < straight + arc) {
    const a = (s - straight) / R;
    return { x: LANE + R * (1 - Math.cos(a)), z: z1 - R * Math.sin(a), yaw: -a };
  }
  return { x: LANE + R + (s - straight - arc), z: z1 - R, yaw: -Math.PI / 2 };
}

// Kinematic bicycle model for manual driving. input: {throttle, steer} in [-1, 1].
export class Car {
  constructor() { this.pose = { x: LANE, z: -40, yaw: 0 }; this.speed = 0; this.wheel = 0; }
  step(input, dt) {
    const target = input.throttle > 0 ? 14 * input.throttle : input.throttle < 0 ? -4 : 0;
    const rate = input.throttle === 0 ? 2.5 : Math.sign(target - this.speed) === Math.sign(this.speed) ? 4 : 8;
    this.speed += Math.max(-rate * dt, Math.min(rate * dt, target - this.speed));
    this.wheel += (input.steer * 0.5 / (1 + Math.abs(this.speed) / 9) - this.wheel) * Math.min(1, 5 * dt);
    this.pose.yaw -= (this.speed * Math.tan(this.wheel) / 2.7) * dt;
    this.pose.x -= Math.sin(this.pose.yaw) * this.speed * dt;
    this.pose.z -= Math.cos(this.pose.yaw) * this.speed * dt;
    return this.pose;
  }
}
