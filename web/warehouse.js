// Endless procedural warehouse: pallet racks, forklifts and packing stations with
// moving robot arms. Same interface as city.js; the same drive renders the same frames.
// Control the model with depth here: it copies flat segmentation colours onto the boxes.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { hash, depthMaterial } from './city.js';

const AISLE = 6.4;     // distance between aisle centres (m); racks stand halfway between
const DEPTH = 2.4;     // depth of a double rack
const CELL = 37;       // distance between cross aisles
const RUN = 29.7;      // rack length between two cross aisles
const BAYS = 11, BAY = RUN / BAYS;
const LEVELS = [0.12, 1.95, 3.7, 5.45];
const CEILING = 9;
const VARIANTS = 7;    // rack geometries are built once and shared, so driving never hitches

// Sim view colour per class, baked into the vertices: one mesh per rack and one
// material keep this scene cheap enough to draw twice per frame.
const COLOURS = {
  floor: '#6c7077', line: '#d9dce1', upright: '#6d7178', beam: '#8b9098', boxA: '#a7abb3', boxB: '#989da6', boxC: '#b4b8bf', wrap: '#c3c7ce',
  pallet: '#7f848c', truck: '#c3c7ce', dark: '#4a4e55', robot: '#d3d6db', belt: '#565b63', ceiling: '#9ba0a8', truss: '#b4b8bf', light: '#eef1f5',
};
export const PALETTES = {};

const flat = (g) => (g.index ? g.toNonIndexed() : g);
const box = (w, h, d, x = 0, y = 0, z = 0) => new THREE.BoxGeometry(w, h, d).translate(x, y + h / 2, z);
function tint(geometry, cls) {
  const g = flat(geometry), { r, g: green, b } = new THREE.Color(COLOURS[cls]), n = g.attributes.position.count, colour = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) colour.set([r, green, b], 3 * i);
  g.deleteAttribute('uv');
  return g.setAttribute('color', new THREE.BufferAttribute(colour, 3));
}
const merged = (parts) => mergeGeometries(Object.entries(parts).flatMap(([cls, list]) => list.map((g) => tint(g, cls))));

function load(parts, x, y, z, r, far = false) {
  parts.pallet.push(box(1, 0.13, 1.15, x, y, z));
  const cls = ['boxA', 'boxB', 'boxC'][Math.floor(r(1) * 3)], h = 0.7 + 0.75 * r(2);
  y += 0.13;
  if (far) parts[r(3) < 0.22 ? 'wrap' : cls].push(box(0.97, h, 1.09, x, y, z));
  else if (r(3) < 0.22) parts.wrap.push(box(0.96, h, 1.08, x, y, z));
  else if (r(3) < 0.45) parts[cls].push(box(0.98, h, 1.1, x, y, z));
  else {
    const rows = 2 + Math.floor(r(4) * 2), step = h / rows;
    for (let k = 0; k < rows; k++) for (const a of [-0.25, 0.25]) for (const b of [-0.28, 0.28]) {
      if (k === rows - 1 && r(10 + 4 * (a > 0) + 2 * (b > 0)) < 0.3) continue;
      parts[r(20 + k * 4 + 2 * (a > 0) + (b > 0)) < 0.75 ? cls : 'boxB'].push(box(0.47, step - 0.025, 0.53, x + a, y + k * step, z + b));
    }
  }
}

// One double rack along z, centred on the origin. With `station`, its last bays (+z end) stay free.
// `far` draws each load as one box, for racks too distant to show the gaps.
function rackGeometry(v, station, far) {
  const parts = Object.fromEntries(Object.keys(COLOURS).map((c) => [c, []]));
  const bays = station ? BAYS - 3 : BAYS, z0 = -RUN / 2;
  for (let b = 0; b <= bays; b++) for (const x of [-1.15, -0.1, 0.1, 1.15]) {
    parts.upright.push(box(0.09, 7.1, 0.1, x, 0, z0 + b * BAY));
    if (x < 0 === (Math.abs(x) > 1)) for (let y = 0.5; y < 6.6; y += 1.2) parts.upright.push(box(1, 0.05, 0.05, x < 0 ? -0.62 : 0.62, y, z0 + b * BAY));
  }
  for (let b = 0; b < bays; b++) {
    const zc = z0 + (b + 0.5) * BAY;
    LEVELS.forEach((y, l) => {
      if (l) for (const x of [-1.15, -0.1, 0.1, 1.15]) parts.beam.push(box(0.06, 0.13, BAY - 0.1, x, y - 0.13, zc));
      for (const x of [-0.62, 0.62]) for (const s of [-0.63, 0.63]) {
        const r = (k) => hash(v, b * 8 + l, (x > 0 ? 2 : 0) + (s > 0 ? 1 : 0), k);
        if (r(0) < 0.86) load(parts, x, y, zc + s, r, far);
      }
    });
  }
  for (const x of [-1.2, 1.2]) for (const z of [z0 - 0.15, z0 + bays * BAY + 0.15]) parts.line.push(box(0.16, 0.5, 0.16, x, 0, z));
  if (station) {
    const z = z0 + (bays + 1.5) * BAY;
    parts.belt.push(box(0.7, 0.1, 6.4, 0.75, 0.75, z));
    for (const s of [-2.8, 0, 2.8]) parts.robot.push(box(0.8, 0.75, 0.08, 0.75, 0, z + s));
    parts.dark.push(box(0.75, 0.45, 0.75, -0.35, 0, z));
    for (const [k, s] of [-2.2, 2.2].entries()) load(parts, -0.5, 0.02, z + s, (n) => hash(v, 99 + k, 3, n));
  }
  return merged(parts);
}

function forkliftGeometry() { // faces +x
  const parts = { truck: [box(1.5, 0.75, 1.05, -0.3, 0.3), box(0.5, 0.45, 1, -0.9, 1.05)], dark: [], robot: [], boxA: [box(1, 0.85, 1.05, 1.45, 0.28)], pallet: [box(1.05, 0.13, 1.1, 1.45, 0.14)] };
  for (const x of [-0.75, 0.3]) for (const z of [-0.48, 0.48]) parts.dark.push(new THREE.CylinderGeometry(0.28, 0.28, 0.2, 14).rotateX(Math.PI / 2).translate(x, 0.28, z));
  for (const z of [-0.45, 0.45]) parts.dark.push(box(0.1, 2.3, 0.1, 0.62, 0.1, z), box(0.06, 1.15, 0.06, -0.75, 1, z), box(0.06, 1.15, 0.06, 0.3, 1, z), box(1.1, 0.05, 0.12, 1.2, 0.1, z * 0.6));
  parts.dark.push(box(1.15, 0.06, 1, -0.22, 2.12), box(0.5, 0.55, 0.55, -0.25, 1.05));
  return merged(parts);
}

const cylinder = (r, h, y = 0) => new THREE.CylinderGeometry(r, r * 1.1, h, 14).translate(0, y + h / 2, 0);

export class Warehouse {
  constructor(renderer, width, height) {
    this.renderer = renderer;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(62, width / height, 0.1, 160);
    this.camera.rotation.order = 'YXZ';
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x777788, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.3);
    sun.position.set(20, 60, 35);
    this.scene.add(sun);
    this.material = new THREE.MeshLambertMaterial({ vertexColors: true });
    this.racks = Array.from({ length: VARIANTS }, (_, v) => [false, true].map((station) => [false, true].map((far) => rackGeometry(v, station, far))));
    const lines = [], lights = [], trusses = [];
    for (const x of [-1.75, 1.75]) lines.push(box(0.1, 0.012, RUN, x, 0, CELL / 2));
    lines.push(box(AISLE - 3.5, 0.012, 0.1, AISLE / 2, 0, 3.4), box(AISLE - 3.5, 0.012, 0.1, AISLE / 2, 0, CELL - 3.4));
    for (let z = 2.3; z < CELL; z += 4.6) lights.push(box(0.35, 0.08, 1.7, 0, CEILING - 0.7, z));
    for (let z = 0; z < CELL; z += 6.17) trusses.push(box(AISLE, 0.35, 0.14, 0, CEILING - 0.5, z));
    trusses.push(box(0.14, 0.5, CELL, AISLE / 2, CEILING - 0.55, CELL / 2));
    this.fixed = merged({ line: lines, light: lights, truss: trusses });
    this.truck = forkliftGeometry();
    this.cells = new Map();
    this.arms = [];
    this.trucks = Array.from({ length: 5 }, () => { const m = this.mesh(this.truck); this.scene.add(m); return m; });
    this.lead = this.mesh(this.truck);  // drives ahead of the camera on the scripted route
    this.scene.add(this.lead);
    this.ground = this.mesh(tint(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2), 'floor'));
    this.roof = this.mesh(tint(new THREE.PlaneGeometry(400, 400).rotateX(Math.PI / 2).translate(0, CEILING, 0), 'ceiling'));
    this.scene.add(this.ground, this.roof);
    this.background = { sim: new THREE.Color('#9ba0a8'), depth: new THREE.Color('#000000') };
  }

  setPalette() {}  // the looks come from the prompt alone

  mesh(geometry) { return new THREE.Mesh(geometry, this.material); }

  arm(seed) { // base, shoulder and elbow joints, gripper with a box
    const joint = () => new THREE.SphereGeometry(0.19, 10, 8);
    this.armGeo ??= {
      base: merged({ robot: [cylinder(0.24, 0.35)] }),
      upper: merged({ robot: [cylinder(0.13, 1.05)], dark: [joint()] }),
      fore: merged({ robot: [cylinder(0.1, 0.95)], dark: [joint(), box(0.34, 0.08, 0.34, 0, 0.95)], boxA: [box(0.42, 0.34, 0.42, 0, 1.03)] }),
    };
    const root = new THREE.Group(), shoulder = new THREE.Group(), elbow = new THREE.Group();
    root.scale.setScalar(1.45);
    root.position.y = 0.45; shoulder.position.y = 0.4; elbow.position.y = 1.05;
    root.add(this.mesh(this.armGeo.base)); shoulder.add(this.mesh(this.armGeo.upper)); elbow.add(this.mesh(this.armGeo.fore));
    shoulder.add(elbow); root.add(shoulder);
    root.userData = { shoulder, elbow, phase: 6.28 * seed };
    return root;
  }

  buildCell(i, j) { // the aisle at x = i * AISLE and the rack to its right
    const g = new THREE.Group(), r = hash(i, j, 7), station = hash(i, j, 8) < 0.55;
    g.position.set(i * AISLE, 0, j * CELL);
    g.add(this.mesh(this.fixed));
    const detail = this.racks[Math.floor(r * VARIANTS)][station ? 1 : 0], rack = this.mesh(detail[1]);
    Object.assign(g.userData, { rack, detail });
    rack.position.set(AISLE / 2, 0, CELL / 2);
    if (hash(i, j, 9) < 0.5) rack.rotation.y = Math.PI;
    if (station) {
      const arm = this.arm(r);
      arm.position.x = -0.35; arm.position.z = -RUN / 2 + (BAYS - 1.5) * BAY;
      rack.add(arm);
      g.userData.arm = arm;
    }
    g.add(rack);
    return g;
  }

  update(pose, time) {
    const { x, z, yaw } = pose, ci = Math.round(x / AISLE), cj = Math.floor(z / CELL), keep = new Set();
    for (let i = ci - 6; i <= ci + 5; i++) for (let j = cj - 3; j <= cj + 2; j++) {
      const key = `${i},${j}`;
      keep.add(key);
      if (!this.cells.has(key)) { const c = this.buildCell(i, j); this.cells.set(key, c); this.scene.add(c); }
    }
    for (const [key, c] of this.cells) if (!keep.has(key)) { this.scene.remove(c); this.cells.delete(key); }
    for (const { position, userData: { rack, detail } } of this.cells.values()) {
      const near = Math.abs(position.x + AISLE / 2 - x) < 2 * AISLE && Math.abs(position.z + CELL / 2 - z) < 1.3 * CELL;
      rack.geometry = detail[near ? 0 : 1];
    }
    for (const c of this.cells.values()) if (c.userData.arm) {
      const a = c.userData.arm, { shoulder, elbow, phase } = a.userData, s = 0.9 * time + phase;
      a.rotation.y = 1.5 * Math.sin(s);
      shoulder.rotation.z = -0.35 - 0.25 * Math.sin(2 * s);
      elbow.rotation.z = -1.5 - 0.35 * Math.cos(2 * s);
    }
    this.ground.position.set(x, 0, z);
    this.roof.position.set(x, 0, z);
    // Forklifts keep to one side of the cross aisles around the camera.
    const span = 60, near = Math.round(z / CELL);
    this.trucks.forEach((t, n) => {
      const row = near - 2 + (n % 4), dir = (row + n) % 2 ? 1 : -1, s = 13 * n + 40 * hash(row, 5) + dir * 1.9 * time;
      t.position.set(x + ((((s - x + span / 2) % span) + span) % span) - span / 2, 0, row * CELL + (dir > 0 ? 2.3 : -2.3));
      t.rotation.y = dir > 0 ? 0 : Math.PI;
    });
    const ahead = scriptedPose(time + 3.2);
    this.lead.position.set(ahead.x, 0, ahead.z);
    this.lead.rotation.y = ahead.yaw + Math.PI / 2;
    this.lead.visible = Math.hypot(ahead.x - x, ahead.z - z) > 4;
    this.camera.position.set(x, 1.7, z);
    this.camera.rotation.set(-0.05, yaw, 0);
  }

  render(kind) {
    this.scene.background = this.background[kind];
    this.scene.overrideMaterial = kind === 'depth' ? depthMaterial : null;
    if (kind === 'depth') depthMaterial.uniforms.near.value = 1.6;
    this.renderer.render(this.scene, this.camera);
  }
}

// Scripted drive: down an aisle, two aisles over along the cross aisle, down the next, and so on.
export function scriptedPose(t, speed = 2.6) {
  const R = 3, arc = (Math.PI / 2) * R, over = 2 * AISLE - 2 * R, down = CELL - 2 * R, lap = down + over + 2 * arc;
  const d = speed * t + 3, n = Math.floor(d / lap), x0 = 2 * AISLE * n, z0 = CELL * (1 - n) - R;
  let s = d - n * lap;
  if (s < down) return { x: x0, z: z0 - s, yaw: 0 };
  s -= down;
  const z1 = z0 - down;
  if (s < arc) return { x: x0 + R * (1 - Math.cos(s / R)), z: z1 - R * Math.sin(s / R), yaw: -s / R };
  s -= arc;
  if (s < over) return { x: x0 + R + s, z: z1 - R, yaw: -Math.PI / 2 };
  s -= over;
  return { x: x0 + R + over + R * Math.sin(s / R), z: z1 - R - R * (1 - Math.cos(s / R)), yaw: -Math.PI / 2 + s / R };
}

// Manual driving: a slow warehouse vehicle with tight steering.
export class Truck {
  constructor() { this.pose = scriptedPose(0); this.speed = 0; this.wheel = 0; }
  step(input, dt) {
    const target = input.throttle > 0 ? 3.6 : input.throttle < 0 ? -1.5 : 0;
    this.speed += Math.max(-3 * dt, Math.min(3 * dt, target - this.speed));
    this.wheel += (input.steer * 0.75 - this.wheel) * Math.min(1, 5 * dt);
    this.pose.yaw -= (this.speed * Math.tan(this.wheel) / 1.5) * dt;
    this.pose.x -= Math.sin(this.pose.yaw) * this.speed * dt;
    this.pose.z -= Math.cos(this.pose.yaw) * this.speed * dt;
    return this.pose;
  }
}
