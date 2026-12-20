// Endless procedural city for the sim side of the demo. Everything is a function
// of the block coordinates, so the same drive always renders the same frames.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

THREE.ColorManagement.enabled = false; // the hex values below are the pixels we want

const PITCH = 96;      // distance between road centres (m)
const ROAD = 16;       // road width, kerb to kerb
const WALK = 4;        // sidewalk width
const LANE = 3;        // lane centre offset from the road centre
const VIEW = 3;        // blocks kept around the car in each direction
const FAR = (VIEW + 0.5) * PITCH, NEAR = FAR - 120;  // blocks rise from the ground between these distances

// [segmentation, sim view] colour per class. The model borrows the segmentation
// colours (magenta sidewalks come out pink), so they are plausible real ones.
const CLASSES = {
  road: ['#3f4043', '#5b5f66'], walk: ['#a8a299', '#8d9096'], building: ['#8a6a55', '#a7abb3'],
  tree: ['#4e7a35', '#7c8f79'], pole: ['#6f7478', '#6d7178'], car: ['#c9ccd0', '#c3c7ce'], mark: ['#ffffff', '#d9dce1'],
};

function hash(...v) {
  let h = 2166136261;
  for (const x of v) { h ^= (x | 0) + 0x9e3779b9; h = Math.imul(h ^ (h >>> 15), 16777619); }
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

const flat = (g) => (g.index ? g.toNonIndexed() : g);
const box = (w, h, d, x = 0, y = 0, z = 0) => new THREE.BoxGeometry(w, h, d).translate(x, y + h / 2, z);

function carGeometry() {
  // Side profile (length along x), extruded to the car's width. Faces +x.
  const p = new THREE.Shape([[-2.2, 0.35], [2.2, 0.35], [2.25, 0.75], [1.2, 0.95], [0.5, 1.45], [-1.1, 1.47], [-1.9, 1.0], [-2.25, 0.95]]
    .map(([x, y]) => new THREE.Vector2(x, y)));
  const body = new THREE.ExtrudeGeometry(p, { depth: 1.7, bevelEnabled: true, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 1 })
    .translate(0, 0, -0.85);
  const parts = [flat(body)];
  for (const x of [-1.35, 1.35]) for (const z of [-0.8, 0.8])
    parts.push(new THREE.CylinderGeometry(0.34, 0.34, 0.24, 14).rotateX(Math.PI / 2).translate(x, 0.34, z).toNonIndexed());
  return mergeGeometries(parts);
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

const depthMaterial = new THREE.ShaderMaterial({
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
      this.mat[name] = { seg: new THREE.MeshBasicMaterial({ color: seg }), sim: new THREE.MeshLambertMaterial({ color: sim }) };
    this.blocks = new Map();
    this.traffic = [];
    for (let i = 0; i < 14; i++) {
      const car = this.mesh(this.geo.car, 'car');
      this.traffic.push(car);
      this.scene.add(car);
    }
    const ground = this.mesh(new THREE.PlaneGeometry(1200, 1200).rotateX(-Math.PI / 2), 'road');
    this.ground = ground;
    this.scene.add(ground);
    this.background = { sim: new THREE.Color('#cfd6df'), seg: new THREE.Color('#a9cbe8'), depth: new THREE.Color('#000000') };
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
    const parts = { walk: [box(inner, 0.16, inner)], building: [], tree: [], pole: [], car: [], mark: [] };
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
        if (hash(i, j, 60 + s, k) < 0.6 && k < 5) parts.car.push(turn(this.geo.car, along + 5, edge + 1.15, 0));
      }
    }
    // Lane dashes on the two roads this block owns (its -x and -z sides).
    for (let k = -edge + 6; k < edge - 4; k += 8) {
      parts.mark.push(box(0.15, 0.012, 3, -PITCH / 2, 0, k), box(3, 0.012, 0.15, k, 0, -PITCH / 2));
    }
    for (const [cls, list] of Object.entries(parts)) {
      if (list.length) g.add(this.mesh(mergeGeometries(list.map(flat)), cls));
    }
    return g;
  }

  update(pose, time) {
    const { x, z, yaw } = pose;
    const ci = Math.floor(x / PITCH), cj = Math.floor(z / PITCH), keep = new Set(), first = !this.blocks.size;
    let built = 0;
    for (let i = ci - VIEW; i <= ci + VIEW; i++) for (let j = cj - VIEW; j <= cj + VIEW; j++) {
      const key = `${i},${j}`;
      keep.add(key);
      // One new block per frame: building a whole row at once would stall the page.
      if (!this.blocks.has(key) && (first || !built++)) {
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
    // A block that appears at full height in the distance is a tower out of nowhere.
    for (const b of this.blocks.values()) {
      const far = Math.max(Math.abs(b.position.x - x), Math.abs(b.position.z - z));
      b.scale.y = Math.max(0.001, THREE.MathUtils.smoothstep(FAR - far, 0, FAR - NEAR));
    }
    this.ground.position.set(x, 0, z);
    this.moveTraffic(pose, time);
    this.camera.position.set(x, 1.5, z);
    this.camera.rotation.set(-0.035, yaw, 0);
  }

  // Oncoming traffic on the nearest road along the car's heading. After a turn each car
  // changes road only while nobody can see it: a car that pops in or out confuses the model.
  moveTraffic({ x, z, yaw }, time) {
    const alongZ = Math.abs(Math.cos(yaw)) > Math.SQRT1_2;
    const dir = alongZ ? Math.sign(Math.cos(yaw)) : Math.sign(Math.sin(yaw)); // +1: heading -z or -x
    const want = { alongZ, dir, road: Math.round((alongZ ? x : z) / PITCH) };
    const restart = !(time >= this.time), dt = restart ? 0 : time - this.time, span = 420, speed = 9;
    this.time = time;
    const place = (n, { alongZ, dir, road }) => {
      const here = alongZ ? z : x, s = n * (span / this.traffic.length) + 14 * hash(road, alongZ ? 1 : 2, n) + dir * speed * time;
      const ahead = ((((s - here + span / 2) % span) + span) % span) - span / 2;
      // Drive on the right: oncoming cars are on the far side of the centre line.
      return { ahead, along: here + ahead, lane: (alongZ ? -dir : dir) * LANE };
    };
    const seen = (on, { along, lane }) => {
      const side = on.road * PITCH + lane, dx = (on.alongZ ? side : along) - x, dz = (on.alongZ ? along : side) - z, far = Math.hypot(dx, dz);
      return far < 110 && -dx * Math.sin(yaw) - dz * Math.cos(yaw) > 0.6 * far - 5;
    };
    this.traffic.forEach((car, n) => {
      const state = car.userData;
      let on = state.on, at = on && place(n, on);
      if (restart || !on || on.alongZ !== want.alongZ || on.dir !== want.dir || on.road !== want.road) {
        const next = place(n, want);
        if (restart || !on || !(seen(on, at) || seen(want, next))) { state.on = on = want; at = next; state.dodge = 0; }
      }
      // Make room for a driver on the wrong side of the road instead of driving through them.
      const mine = (on.alongZ ? x : z) - on.road * PITCH, gap = at.lane - mine;
      let dodge = 0;
      if (Math.abs(gap) < 2.6 && Math.abs(at.ahead) < 45) {
        const right = mine + 2.6, left = mine - 2.6;
        dodge = (gap >= 0 && right <= 5) || left < -5 ? right - at.lane : left - at.lane;
      }
      state.dodge += (dodge - state.dodge) * Math.min(1, 2.5 * dt);
      const side = on.road * PITCH + at.lane + state.dodge;
      if (on.alongZ) { car.position.set(side, 0, at.along); car.rotation.y = on.dir > 0 ? -Math.PI / 2 : Math.PI / 2; }
      else { car.position.set(at.along, 0, side); car.rotation.y = on.dir > 0 ? 0 : Math.PI; }
    });
  }

  render(kind) {
    this.scene.background = this.background[kind];
    this.scene.overrideMaterial = kind === 'depth' ? depthMaterial : null;
    if (kind !== 'depth') this.scene.traverse((m) => { if (m.userData.cls) m.material = this.mat[m.userData.cls][kind]; });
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
