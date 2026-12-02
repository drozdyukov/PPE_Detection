const byId = (id) => document.getElementById(id);
const file = byId("file");
const slider = byId("confidence");
const canvas = byId("result");
const context = canvas.getContext("2d");
const video = byId("stream");
const snapshot = document.createElement("canvas");
const capture = snapshot.getContext("2d");

const names = ["Перчатки", "Жилет", "Очки", "Каска", "Маска", "Защитная обувь"];
const colors = ["#9beab7", "#ffd373", "#82dafa", "#f7b3ff", "#ffae91", "#d9efa2"];
let ready = false;
let mode = "photo";
let photoRequest = null;
let camera = null;

function message(text = "", error = false) {
  byId("message").textContent = text;
  byId("message").classList.toggle("error", error);
}

function controls() {
  byId("detect").disabled = !ready || !file.files.length || !!photoRequest;
  byId("start").disabled = !ready || !!camera;
  byId("stop").disabled = !camera;
}

function table(detections, hasResult) {
  byId("count").value = detections.length;
  const rows = detections.map((detection) => {
    const row = document.createElement("tr");
    row.insertCell().textContent = names[detection.class_id];
    row.insertCell().textContent = `${Math.round(detection.confidence * 100)} %`;
    return row;
  });
  byId("detections").replaceChildren(...rows);
  byId("detection-table").hidden = !detections.length;
  const empty = byId("no-results");
  empty.hidden = !!detections.length;
  empty.textContent = hasResult
    ? "При выбранном пороге ничего не найдено."
    : "Результаты появятся после распознавания.";
}

function resetView() {
  canvas.hidden = true;
  byId("empty").hidden = false;
  byId("empty").textContent = mode === "photo" ? "Выберите фотографию" : "Включите веб-камеру";
  byId("frame-status").textContent = mode === "photo" ? "Ожидание фото" : "Камера выключена";
  table([], false);
}

function show(image, result, caption) {
  const scale = Math.min(1, 1200 / Math.max(result.width, result.height));
  canvas.width = Math.max(1, Math.round(result.width * scale));
  canvas.height = Math.max(1, Math.round(result.height * scale));
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  const xScale = canvas.width / result.width;
  const yScale = canvas.height / result.height;
  const size = Math.max(12, Math.round(canvas.width / 60));
  context.font = `600 ${size}px system-ui`;
  context.textBaseline = "top";
  context.lineWidth = Math.max(2, size / 6);
  for (const detection of result.detections) {
    const [left, top, right, bottom] = detection.box;
    const x = left * xScale;
    const y = top * yScale;
    const label = `${names[detection.class_id]} ${Math.round(detection.confidence * 100)} %`;
    const width = Math.min(canvas.width, context.measureText(label).width + 10);
    const labelX = Math.max(0, Math.min(x, canvas.width - width));
    const labelY = Math.max(0, y - size - 5);
    context.strokeStyle = colors[detection.class_id];
    context.strokeRect(x, y, (right - left) * xScale, (bottom - top) * yScale);
    context.fillStyle = colors[detection.class_id];
    context.fillRect(labelX, labelY, width, size + 5);
    context.fillStyle = "#13231a";
    context.fillText(label, labelX + 5, labelY + 2, Math.max(1, width - 10));
  }
  canvas.hidden = false;
  byId("empty").hidden = true;
  byId("frame-status").textContent = caption;
  table(result.detections, true);
}

async function predict(payload, signal) {
  const response = await fetch(`/api/predict?confidence=${slider.value / 100}`, {
    method: "POST",
    headers: {"Content-Type": "application/octet-stream"},
    body: payload,
    signal,
  });
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(typeof result.detail === "string" ? result.detail : "Ошибка запроса.");
    error.status = response.status;
    throw error;
  }
  return result;
}

function cancelPhoto() {
  photoRequest?.abort();
  photoRequest = null;
}

async function detectPhoto() {
  const selected = file.files[0];
  if (!selected || photoRequest || !ready) return;
  if (selected.size > 12 * 1024 * 1024) {
    message("Размер файла превышает 12 МиБ.", true);
    return;
  }
  const request = new AbortController();
  photoRequest = request;
  controls();
  byId("frame-status").textContent = "Распознавание…";
  message();
  let image;
  try {
    const result = await predict(selected, request.signal);
    image = await createImageBitmap(selected, {imageOrientation: "from-image"});
    if (photoRequest === request) show(image, result, "Фото обработано");
  } catch (error) {
    if (photoRequest === request) {
      resetView();
      byId("frame-status").textContent = "Ошибка фото";
      message(error.message || "Не удалось распознать фото.", true);
    }
  } finally {
    image?.close();
    if (photoRequest === request) {
      photoRequest = null;
      controls();
    }
  }
}

function stopCamera(reset = true) {
  if (camera) {
    camera.request.abort();
    clearTimeout(camera.timer);
    camera.stream?.getTracks().forEach((track) => track.stop());
    camera = null;
  }
  video.pause();
  video.srcObject = null;
  controls();
  if (reset) resetView();
}

async function nextFrame(session) {
  if (camera !== session) return;
  const started = performance.now();
  try {
    if (video.readyState >= 2 && video.videoWidth > 0) {
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      snapshot.width = Math.max(1, Math.round(video.videoWidth * scale));
      snapshot.height = Math.max(1, Math.round(video.videoHeight * scale));
      capture.drawImage(video, 0, 0, snapshot.width, snapshot.height);
      const jpeg = await new Promise((resolve) => snapshot.toBlob(resolve, "image/jpeg", .84));
      if (camera !== session) return;
      if (!jpeg) throw new Error("Не удалось получить кадр с камеры.");
      const result = await predict(jpeg, session.request.signal);
      if (camera !== session) return;
      session.completedAt.push(performance.now());
      if (session.completedAt.length > 10) session.completedAt.shift();
      const elapsed = session.completedAt.at(-1) - session.completedAt[0];
      const caption = session.completedAt.length < 6
        ? "Камера включена"
        : `Камера · ${((session.completedAt.length - 1) * 1000 / elapsed).toFixed(1)} кадр/с`;
      // Use the encoded frame that the server decoded, so boxes and pixels stay aligned.
      const image = await createImageBitmap(jpeg);
      try {
        if (camera === session) show(image, result, caption);
      } finally {
        image.close();
      }
    }
  } catch (error) {
    if (camera !== session) return;
    if (error.status !== 429) {
      stopCamera();
      if (error.status === 423) checkStatus();
      message(error.message || "Ошибка распознавания с камеры.", true);
      return;
    }
  }
  if (camera === session) {
    session.timer = setTimeout(() => nextFrame(session), Math.max(0, 200 - (performance.now() - started)));
  }
}

async function startCamera() {
  if (!ready || camera) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    message("Камера недоступна. Откройте приложение через localhost.", true);
    return;
  }
  const session = {request: new AbortController(), stream: null, timer: null, completedAt: []};
  camera = session;
  controls();
  message("Разрешите в браузере доступ к камере.");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    if (camera !== session) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    session.stream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (camera === session) {
          stopCamera();
          message("Камера отключилась.", true);
        }
      });
    }
    video.srcObject = stream;
    await video.play();
    if (camera === session) {
      message();
      nextFrame(session);
    }
  } catch (error) {
    if (camera !== session) return;
    stopCamera();
    const text = error.name === "NotAllowedError"
      ? "Доступ к камере запрещён. Проверьте разрешения браузера и macOS."
      : "Камера недоступна. Проверьте подключение и закройте другие приложения камеры.";
    message(text, true);
  }
}

function setMode(next) {
  if (mode === next) return;
  cancelPhoto();
  stopCamera(false);
  mode = next;
  byId("photo-controls").hidden = mode !== "photo";
  byId("camera-controls").hidden = mode !== "camera";
  byId("photo-mode").setAttribute("aria-pressed", String(mode === "photo"));
  byId("camera-mode").setAttribute("aria-pressed", String(mode === "camera"));
  message();
  resetView();
  controls();
}

async function checkStatus() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("status");
    const status = await response.json();
    ready = status.ready;
    if (status.paused) {
      cancelPhoto();
      if (camera) stopCamera();
      byId("model").textContent = "Идёт обучение";
      message("Распознавание возобновится после завершения обучения.");
      controls();
      return;
    }
    if (byId("model").textContent === "Идёт обучение") message();
    byId("model").textContent = status.preview ? "Модель · предпросмотр" : ready ? "Модель подключена" : "Модель не подключена";
    if (!ready) message("Запустите приложение с локальным файлом весов.", true);
  } catch {
    ready = false;
    byId("model").textContent = "Сервер недоступен";
    message("Проверьте запуск локального приложения.", true);
  }
  controls();
}

byId("photo-mode").addEventListener("click", () => setMode("photo"));
byId("camera-mode").addEventListener("click", () => setMode("camera"));
byId("detect").addEventListener("click", detectPhoto);
byId("start").addEventListener("click", startCamera);
byId("stop").addEventListener("click", () => {
  stopCamera();
  message();
});
file.addEventListener("change", () => {
  cancelPhoto();
  resetView();
  message();
  controls();
  if (file.files.length) byId("empty").textContent = file.files[0].name;
});
slider.addEventListener("input", () => {
  byId("confidence-value").value = `${slider.value} %`;
});
window.addEventListener("pagehide", () => {
  cancelPhoto();
  stopCamera();
});
checkStatus();
setInterval(checkStatus, 1500);
