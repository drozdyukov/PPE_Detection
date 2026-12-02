const byId = (id) => document.getElementById(id);
const canvas = byId("editor");
const ctx = canvas.getContext("2d");
const sampleSelect = byId("samples");
const classSelect = byId("class");
const review = byId("reviewed");
const boxList = byId("box-list");
const names = ["Перчатки", "Жилет", "Очки", "Каска", "Маска", "Защитная обувь"];
const colors = ["#9beab7", "#ffd373", "#82dafa", "#f7b3ff", "#ffae91", "#d9efa2"];
const corners = [["left", "top"], ["left", "bottom"], ["right", "top"], ["right", "bottom"]];
const endpoint = "/api/annotations";

let sample = null;
let image = null;
let boxes = [];
let selected = -1;
let dirty = false;
let busy = false;
let gesture = null;
let forceNew = false;

for (const [id, name] of names.entries()) classSelect.add(new Option(name, id));

function message(text = "", error = false) {
  byId("message").textContent = text;
  byId("message").classList.toggle("error", error);
}

async function request(path, options) {
  const response = await fetch(endpoint + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Запрос не выполнен.");
  return data;
}

function controls() {
  const unavailable = !sample || busy;
  byId("upload").disabled = busy;
  sampleSelect.disabled = busy;
  classSelect.disabled = unavailable;
  byId("reload").disabled = unavailable;
  byId("new-box").disabled = unavailable;
  byId("new-box").setAttribute("aria-pressed", forceNew);
  byId("remove").disabled = unavailable || selected < 0;
  byId("save").disabled = unavailable || !dirty;
  review.disabled = unavailable;
  byId("confirm").disabled = unavailable || !review.checked || (!dirty && !!sample?.confirmed);
  const status = dirty ? "Есть несохранённые правки"
    : sample?.confirmed ? `Подтверждена · версия ${sample.revision}`
    : sample?.confirmed_revision ? `Черновик · для экспорта версия ${sample.confirmed_revision}`
    : sample ? "Черновик" : "Фото не выбрано";
  byId("frame-status").textContent = status;
}

function draw() {
  if (!image) return;
  const {width: w, height: h} = canvas;
  ctx.drawImage(image, 0, 0, w, h);
  const scale = w / canvas.getBoundingClientRect().width || 1;
  for (const [index, box] of boxes.entries()) {
    const color = colors[box.class_id];
    ctx.strokeStyle = color;
    ctx.lineWidth = (index === selected ? 3 : 2) * scale;
    ctx.strokeRect(box.left * w, box.top * h, (box.right - box.left) * w, (box.bottom - box.top) * h);
    ctx.font = `600 ${14 * scale}px system-ui`;
    const label = `${index + 1} · ${names[box.class_id]}`;
    const labelWidth = Math.min(w, ctx.measureText(label).width + 8 * scale);
    const x = Math.min(box.left * w, w - labelWidth);
    const y = Math.max(0, box.top * h - 20 * scale);
    ctx.fillStyle = color;
    ctx.fillRect(x, y, labelWidth, 20 * scale);
    ctx.fillStyle = "#13231a";
    ctx.fillText(label, x + 4 * scale, y + 15 * scale, Math.max(1, labelWidth - 8 * scale));
    if (index === selected) {
      ctx.fillStyle = color;
      for (const [hx, hy] of corners) {
        ctx.fillRect(box[hx] * w - 4 * scale, box[hy] * h - 4 * scale, 8 * scale, 8 * scale);
      }
    }
  }
}

function render() {
  draw();
  const items = boxes.map((box, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${index + 1}. ${names[box.class_id]}`;
    button.setAttribute("aria-pressed", index === selected);
    button.disabled = busy;
    button.addEventListener("click", () => selectBox(index));
    item.append(button);
    return item;
  });
  boxList.replaceChildren(...items);
  byId("count").value = boxes.length;
  controls();
}

function selectBox(index) {
  selected = index;
  forceNew = false;
  if (index >= 0) classSelect.value = boxes[index].class_id;
  render();
}

function changed() {
  dirty = true;
  review.checked = false;
  message();
  render();
}

async function refreshList() {
  const data = await request("");
  sampleSelect.replaceChildren(new Option("Выберите фото", ""));
  for (const item of data) {
    sampleSelect.add(new Option(`${item.name} · ${item.confirmed ? "подтверждено" : "черновик"}`, item.id));
  }
  sampleSelect.value = sample?.id ?? "";
}

async function openSample(item) {
  const response = await fetch(`${endpoint}/${item.id}/image`);
  if (!response.ok) throw new Error("Не удалось открыть фото.");
  const picture = await createImageBitmap(await response.blob());
  image?.close();
  image = picture;
  sample = item;
  boxes = item.boxes;
  forceNew = false;
  selected = -1;
  dirty = false;
  review.checked = false;
  const scale = Math.min(1, 1500 / Math.max(item.width, item.height));
  canvas.width = Math.max(1, Math.round(item.width * scale));
  canvas.height = Math.max(1, Math.round(item.height * scale));
  canvas.hidden = false;
  byId("empty").hidden = true;
  byId("hint").hidden = false;
}

function discardAllowed() {
  return !dirty || window.confirm("Открыть другое фото без сохранения правок?");
}

async function operation(task) {
  if (busy) return;
  busy = true;
  render();
  message();
  try {
    await task();
  } catch (error) {
    message(error.message || "Не удалось выполнить действие.", true);
  } finally {
    busy = false;
    render();
  }
}

byId("upload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file || !discardAllowed()) return;
  operation(async () => {
    const item = await request(`?name=${encodeURIComponent(file.name)}`, {
      method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file,
    });
    await openSample(item);
    await refreshList();
  });
});

sampleSelect.addEventListener("change", () => {
  const id = sampleSelect.value;
  sampleSelect.value = sample?.id ?? "";
  if (!id || !discardAllowed()) return;
  operation(async () => {
    await openSample(await request(`/${id}`));
    sampleSelect.value = id;
  });
});

function save(confirmed) {
  if (!sample || (confirmed && !review.checked)) return;
  operation(async () => {
    sample = await request(`/${sample.id}`, {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({expected_revision: sample.revision, confirmed, boxes}),
    });
    boxes = sample.boxes;
    dirty = false;
    review.checked = false;
    await refreshList();
    message(confirmed ? "Версия доступна для экспорта." : "Черновик сохранён.");
  });
}

function removeBox() {
  if (busy || selected < 0) return;
  boxes.splice(selected, 1);
  selected = -1;
  changed();
}

byId("save").addEventListener("click", () => save(false));
byId("confirm").addEventListener("click", () => save(true));
byId("remove").addEventListener("click", removeBox);
byId("new-box").addEventListener("click", () => {
  selected = -1;
  forceNew = !forceNew;
  render();
});
byId("reload").addEventListener("click", () => {
  if (sample && discardAllowed()) operation(async () => {
    await openSample(await request(`/${sample.id}`));
    await refreshList();
  });
});
review.addEventListener("change", controls);
classSelect.addEventListener("change", () => {
  if (selected < 0) return;
  boxes[selected].class_id = Number(classSelect.value);
  changed();
});

const clamp = (n, min = 0, max = 1) => Math.min(max, Math.max(min, n));

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return {x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height), w: rect.width, h: rect.height};
}

function inside(box, position) {
  return box.left <= position.x && position.x <= box.right && box.top <= position.y && position.y <= box.bottom;
}

canvas.addEventListener("pointerdown", (event) => {
  if (!sample || busy || gesture || event.button !== 0) return;
  const start = point(event);
  const active = boxes[selected];
  const corner = active && corners.find(([x, y]) =>
    Math.hypot((start.x - active[x]) * start.w, (start.y - active[y]) * start.h) <= 12
  );
  const target = forceNew ? -1 : corner ? selected : boxes.findLastIndex((box) => inside(box, start));
  if (target >= 0) selectBox(target);
  gesture = {start, corner, target, original: target >= 0 ? {...boxes[target]} : null, pointer: event.pointerId};
  canvas.setPointerCapture(event.pointerId);
});

function drag(event) {
  if (!gesture || event.pointerId !== gesture.pointer) return;
  const current = point(event);
  const {target, original, start, corner} = gesture;
  const dx = current.x - start.x;
  const dy = current.y - start.y;
  if (target < 0) {
    if (!gesture.preview && Math.hypot(dx * start.w, dy * start.h) < 4) return;
    if (!gesture.preview && boxes.length >= 500) {
      message("На одном фото можно сохранить до 500 рамок.", true);
      return;
    }
    const box = {class_id: Number(classSelect.value), left: Math.min(start.x, current.x),
      top: Math.min(start.y, current.y), right: Math.max(start.x, current.x), bottom: Math.max(start.y, current.y)};
    if (!gesture.preview) boxes.push(box);
    else boxes[boxes.length - 1] = box;
    gesture.preview = true;
    selected = boxes.length - 1;
  } else if (corner) {
    const [x, y] = corner;
    const minX = 1.01 / sample.width;
    const minY = 1.01 / sample.height;
    const nextX = x === "left" ? clamp(original[x] + dx, 0, Math.max(0, original.right - minX))
      : clamp(original[x] + dx, Math.min(1, original.left + minX), 1);
    const nextY = y === "top" ? clamp(original[y] + dy, 0, Math.max(0, original.bottom - minY))
      : clamp(original[y] + dy, Math.min(1, original.top + minY), 1);
    boxes[target] = {...original, [x]: nextX, [y]: nextY};
  } else {
    const moveX = clamp(dx, -original.left, 1 - original.right);
    const moveY = clamp(dy, -original.top, 1 - original.bottom);
    boxes[target] = {...original, left: original.left + moveX, right: original.right + moveX,
      top: original.top + moveY, bottom: original.bottom + moveY};
  }
  draw();
}

canvas.addEventListener("pointermove", drag);
canvas.addEventListener("pointerup", (event) => {
  if (!gesture || event.pointerId !== gesture.pointer) return;
  drag(event);
  const {target, original, preview} = gesture;
  gesture = null;
  if (preview) {
    forceNew = false;
    const box = boxes.at(-1);
    if ((box.right - box.left) * sample.width < 1 || (box.bottom - box.top) * sample.height < 1) {
      boxes.pop();
      selected = -1;
      render();
    } else changed();
  } else if (original && Object.keys(original).some((key) => original[key] !== boxes[target][key])) {
    changed();
  }
});
canvas.addEventListener("lostpointercapture", () => {
  if (!gesture) return;
  if (gesture.preview) {
    boxes.pop();
    selected = -1;
  }
  if (gesture.original) boxes[gesture.target] = gesture.original;
  gesture = null;
  render();
});
window.addEventListener("resize", draw);
window.addEventListener("beforeunload", (event) => {
  if (dirty) event.preventDefault();
});
operation(refreshList);
