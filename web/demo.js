// Browser side of the live demo: run the sim, stream control frames to the
// model at a fixed rate, and play back what it returns. Frame i out matches frame i in.
import * as THREE from 'three';
import * as cityScene from './city.js';
import * as warehouseScene from './warehouse.js';

const { W, H, FPS } = window.LIVE;  // frame size and control rate, from modal_app/demo.py
// When the browser or the connection stalls, pause the sim instead of sending a
// burst: the server drains a backlog only slowly, so the delay would stay high.
const MAX_AHEAD = Math.round(0.4 * FPS);  // frames sent but not returned yet; normal is about 11 of 40
const MAX_ENCODING = 3;  // frames waiting in the video encoder
const STREET = 'The camera glides along a wide asphalt street with white lane markings. '
  + 'Tall brick, concrete and glass buildings with rows of windows and ground-floor shops line both sides. Green leafy trees and street lamps '
  + 'stand along the sidewalks, parked cars line the kerb, and oncoming cars pass on the left. ';
const END = 'Photorealistic, sharp detail, natural colours, realistic materials, stable camera.';
const CITY = {
  Afternoon: 'Smooth forward tracking shot through a modern city on a clear late afternoon, filmed above the road at eye level. ' + STREET + 'Warm low sunlight casts long shadows across the road and reflects off windows and car paint. ' + END,
  Rain: 'Heavy rain. Smooth forward tracking shot through a modern city in a downpour under dark grey clouds, filmed above the road at eye level. '
    + 'The camera glides along a wide, soaking wet asphalt street with white lane markings that mirrors headlights, buildings and shop signs, with puddles along the kerb. '
    + 'Tall brick, concrete and glass buildings with rows of lit windows and ground-floor shops line both sides. Green leafy trees and street lamps stand along the wet sidewalks, '
    + 'parked cars line the kerb, and oncoming cars with headlights on pass on the left. The light is flat and cool. ' + END,
  Night: 'Night-time, long after sunset. Smooth forward tracking shot through a dark modern city at night, filmed above the road at eye level. ' + STREET + 'Street lamps, lit windows, neon shop signs and headlights glow against a black sky and reflect off the dark road. ' + END,
  Snow: 'Heavy winter snow. Smooth forward tracking shot through a snow-covered modern city, filmed above the road at eye level. '
    + 'The camera glides along a wide street covered in packed snow with dark tyre tracks. Tall brick, concrete and glass buildings with rows of windows and ground-floor shops line both sides. '
    + 'Snow-covered evergreen trees and street lamps stand along white snowy sidewalks, parked cars with snow on their roofs line the kerb, and oncoming cars pass on the left. '
    + 'Snowflakes fall, and the sky is overcast and white. ' + END,
};
// Depth says nothing about a flat floor, so the prompt must not mention lines or machines there: the model would draw them.
const RACKS = 'Tall pallet racks with steel uprights and beams rise on both sides, stacked with cardboard boxes on wooden pallets. '
  + 'A yellow forklift carrying boxes drives ahead in the aisle, and white industrial robot arms stand at the ends of some racks. ';
const WAREHOUSE_END = 'Photorealistic, sharp detail, realistic materials, stable camera.';
const WAREHOUSE = {
  'Day shift': 'Smooth forward tracking shot through a large modern distribution warehouse, filmed at eye level. The camera glides down a long aisle over a clean, empty, plain grey polished concrete floor. '
    + RACKS + 'Rows of bright LED lights hang from the white steel roof trusses and reflect softly on the floor. ' + WAREHOUSE_END,
  Sunset: 'An old warehouse at sunset. The lamps are off, and warm golden sunlight streams in low through windows at the far end, casting long shadows and lighting dust in the air above a bare worn concrete floor. ' + RACKS + WAREHOUSE_END,
  'Emergency lights': 'Night in a dark warehouse lit only by dim red emergency lights. Deep red glow on the racks and the bare concrete floor, black shadows, no white light. ' + RACKS + 'Moody, low-key, cinematic. ' + WAREHOUSE_END,
  'Cold store': 'An industrial deep-freeze warehouse at minus thirty degrees. Thick white frost and snow-like ice coat every rack, beam, pallet and box, icicles hang from the beams, and the bare floor is white with frost. Dense pale blue freezing fog fills the aisle. '
    + RACKS + 'Cold blue-white light. ' + WAREHOUSE_END,
};
// Each scene is a simulator, the view of it the model gets, its scripted drive, a vehicle for manual driving, and its looks.
const SCENES = {
  City: { Sim: cityScene.City, Vehicle: cityScene.Car, looks: CITY, control: 'seg', start: 10, ...cityScene },
  Warehouse: { Sim: warehouseScene.Warehouse, Vehicle: warehouseScene.Truck, looks: WAREHOUSE, control: 'depth', start: 2.6, ...warehouseScene },
};

const $ = (id) => document.getElementById(id);
for (const id of ['sim', 'real']) Object.assign($(id), { width: W, height: H });
$('sim').parentElement.parentElement.style.setProperty('--ratio', `${W} / ${H}`);
const simCtx = $('sim').getContext('2d'), realCtx = $('real').getContext('2d');
const ctl = new OffscreenCanvas(W, H), ctlCtx = ctl.getContext('2d', { alpha: false });
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(W, H, false);
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;

const keys = new Set();
const DRIVE = { KeyW: 1, KeyA: 1, KeyS: 1, KeyD: 1, ArrowUp: 1, ArrowLeft: 1, ArrowDown: 1, ArrowRight: 1 };
let scene = SCENES.City, look = 'Afternoon', session = null, autopilot = true;
const simOf = (sc) => (sc.sim ??= new sc.Sim(renderer, W, H));

addEventListener('keydown', (e) => {
  if (!DRIVE[e.code]) return;
  e.preventDefault();
  keys.add(e.code);
  if (autopilot) setAuto(false);
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());

function setAuto(on) {
  autopilot = on;
  $('auto').setAttribute('aria-pressed', on);
  if (!on && session) { session.car.pose = { ...session.pose }; session.car.speed = scene.start; }
}
$('auto').onclick = () => { if (autopilot) setAuto(false); else { setAuto(true); start(); } };

function button(parent, text, onclick) {
  const b = document.createElement('button');
  b.textContent = text;
  b.onclick = onclick;
  parent.append(b);
}
function showLooks() {
  $('looks').replaceChildren();
  for (const name of Object.keys(scene.looks)) button($('looks'), name, () => { look = name; start(); });
}
for (const [name, sc] of Object.entries(SCENES))
  button($('scenes'), name, () => { scene = sc; look = Object.keys(sc.looks)[0]; showLooks(); start(); });
showLooks();

function message(text) { $('msg').textContent = text; $('msg').hidden = !text; }

function start() {
  session?.close();
  for (const b of $('looks').children) b.setAttribute('aria-pressed', b.textContent === look);
  for (const b of $('scenes').children) b.setAttribute('aria-pressed', SCENES[b.textContent] === scene);
  simOf(scene).setPalette(scene.PALETTES[look]);
  session = new Session(scene, scene.looks[look]);
}

class Session {
  constructor(scene, prompt) {
    this.scene = scene;
    this.car = new scene.Vehicle();
    this.pose = scene.scriptedPose(0);
    this.frame = 0; this.got = 0; this.sentAt = []; this.queue = []; this.arrivals = []; this.lags = [];
    this.trace = [];  // per frame: [arrival (ms), total delay, part of it spent on the server]
    this.live = false; this.closed = false;
    const failed = (e) => { if (!this.closed) { this.close(); message(`Video error: ${e.message}`); } };
    // Not JPEG: canvas.convertToBlob runs at idle priority and can stall for a second.
    this.encoder = new VideoEncoder({
      output: (chunk) => {
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        if (!this.closed && this.ws.readyState === 1) this.ws.send(bytes);
      },
      error: failed,
    });
    this.encoder.configure({ codec: 'avc1.42E01F', width: W, height: H, framerate: FPS, bitrate: 6e6,
      latencyMode: 'realtime', hardwareAcceleration: 'prefer-software', avc: { format: 'annexb' } });
    this.decoder = new VideoDecoder({ output: (f) => this.queue.push(f), error: failed });
    this.decoder.configure({ codec: 'avc1.42E01F', optimizeForLatency: true });
    this.draw();
    message('Connecting…');
    const url = new URL('ws', location.href);
    url.protocol = url.protocol.replace('http', 'ws');
    url.search = location.search;
    this.ws = new WebSocket(url);
    this.ws.binaryType = 'arraybuffer';
    this.ws.onopen = () => this.ws.send(JSON.stringify({ prompt, control: scene.control }));
    this.ws.onmessage = (e) => (typeof e.data === 'string' ? this.status(JSON.parse(e.data)) : this.receive(e.data));
    this.ws.onclose = () => { if (!this.closed) { this.close(); message('The stream ended. Pick a look to start again.'); } };
  }

  status(m) {
    if (m.type === 'ready') { message(''); this.live = true; this.next = performance.now(); } else message(m.text);
  }

  close() {
    this.closed = true; this.live = false; this.ws.close();
    for (const codec of [this.encoder, this.decoder]) if (codec.state !== 'closed') codec.close();
    this.queue.splice(0).forEach((f) => f.close());
  }

  draw() {
    const t = this.frame / FPS;
    const sim = simOf(this.scene);
    sim.update(this.pose, t);
    sim.render(this.scene.control);
    ctlCtx.drawImage(renderer.domElement, 0, 0);
    sim.render('sim');
    simCtx.drawImage(renderer.domElement, 0, 0);
  }

  step() {
    const dt = 1 / FPS;
    if (autopilot) {
      const before = this.pose;
      this.pose = this.scene.scriptedPose(this.frame / FPS);
      this.kmh = 3.6 * Math.hypot(this.pose.x - before.x, this.pose.z - before.z) / dt;
    } else {
      const on = (...c) => c.some((k) => keys.has(k));
      const input = { throttle: on('KeyW', 'ArrowUp') - on('KeyS', 'ArrowDown'), steer: on('KeyD', 'ArrowRight') - on('KeyA', 'ArrowLeft') };
      this.pose = { ...this.car.step(input, dt) };
      this.kmh = 3.6 * Math.abs(this.car.speed);
    }
    this.draw();
    this.sentAt.push(performance.now());
    this.frame++;
    const image = new VideoFrame(ctl, { timestamp: Math.round((this.frame - 1) * 1e6 / FPS) });
    this.encoder.encode(image, { keyFrame: this.frame % 60 === 1 });
    image.close();
  }

  receive(data) {
    const i = this.got++, now = performance.now();
    this.arrivals.push(now);
    if (this.arrivals.length > 121) this.arrivals.shift();
    this.lags.push(now - this.sentAt[i]);
    if (this.lags.length > 60) this.lags.shift();
    const head = new DataView(data), key = head.getUint8(0);
    this.trace.push([now, now - this.sentAt[i], head.getUint16(1)]);
    if (this.decoder.state === 'configured')
      this.decoder.decode(new EncodedVideoChunk({ type: key ? 'key' : 'delta', timestamp: i * 1e6 / FPS, data: new Uint8Array(data, 3) }));
  }

  // Called on a timer, not on repaint: a slow display must not slow the model's input.
  pump(now) {
    if (!this.live) return;
    for (let n = 0; n < 2 && now >= this.next && this.frame - this.got < MAX_AHEAD && this.encoder.encodeQueueSize < MAX_ENCODING; n++) {
      this.next = Math.max(this.next + 1000 / FPS, now - 2000 / FPS);
      this.step();
    }
  }

  tick(now) {
    if (!this.live) return;
    // Frames arrive four at a time; play them at an even rate.
    if (this.queue.length && now >= (this.show ?? 0)) {
      while (this.queue.length > 9) this.queue.shift().close();
      const bmp = this.queue.shift();
      realCtx.drawImage(bmp, 0, 0);
      bmp.close();
      const rate = this.queue.length > 5 ? FPS * 1.15 : FPS;
      this.show = Math.max((this.show ?? now) + 1000 / rate, now - 1000 / FPS);
    }
    if (this.got > 8 && now > (this.stat ?? 0)) {
      this.stat = now + 400;
      const a = this.arrivals, l = [...this.lags].sort((x, y) => x - y);
      $('fps').textContent = (1000 * (a.length - 1) / (a.at(-1) - a[0])).toFixed(1);
      $('lat').textContent = Math.round(l[l.length >> 1]);
      $('kmh').textContent = Math.round(this.kmh ?? 0);
    }
  }
}

function loop(now) { session?.tick(now); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
// A worker's timer keeps its pace when the page is busy or in the background.
const clock = new Worker(URL.createObjectURL(new Blob(['setInterval(() => postMessage(0), 8)'])));
clock.onmessage = () => session?.pump(performance.now());
start();
window.demo = { SCENES, get session() { return session; } };
