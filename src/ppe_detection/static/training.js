const byId = (id) => document.getElementById(id);
const live = new Set(["queued", "preparing", "training", "evaluating", "checking"]);
const labels = {
  Gloves: "Перчатки", Vest: "Жилет", goggles: "Очки", helmet: "Каска",
  mask: "Маска", safety_shoe: "Защитная обувь",
};
let job = null;
let sending = false;
let stopping = false;
let connected = false;

function message(text = "") {
  byId("message").textContent = text;
  byId("message").classList.toggle("error", !!text);
}

async function request(path = "", body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  };
  const response = await fetch("/api/jobs" + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Не удалось выполнить запрос.");
  return data;
}

function controls() {
  const running = !!job && live.has(job.phase);
  for (const id of ["start-job", "epochs", "batch", "pilot"]) {
    byId(id).disabled = running || sending || !connected;
  }
  byId("cancel-job").disabled = !running || sending || stopping || !connected;
}

function show(data) {
  if (job?.id !== data.job?.id || !live.has(data.job?.phase)) stopping = false;
  job = data.job;
  byId("active-model").textContent = data.active ? "Рабочая модель подключена" : "Рабочая модель ещё не подключена";
  byId("job-phase").textContent = job?.message ?? "Запусков пока нет.";
  const progress = byId("epoch-progress");
  const count = byId("epoch-count");
  progress.hidden = count.hidden = !job;
  if (job) {
    progress.max = job.epochs;
    progress.value = job.completed_epochs ?? 0;
    count.textContent = `Эпохи: ${progress.value} из ${progress.max}`;
  }
  const reasons = (job?.reasons ?? []).map((reason) => {
    const item = document.createElement("li");
    item.textContent = reason;
    return item;
  });
  byId("reasons").replaceChildren(...reasons);
  byId("reasons").hidden = !reasons.length;
  const log = byId("job-log");
  const text = (job?.log ?? "Записей пока нет.").replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "");
  if (text !== log.textContent) {
    const atBottom = log.scrollHeight - log.clientHeight - log.scrollTop < 30;
    log.textContent = text;
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  const metrics = job?.evaluation;
  byId("metrics").hidden = !metrics;
  if (metrics) {
    byId("summary-metrics").textContent = `mAP@0.50:0.95 ${metrics.overall.map50_95.toFixed(3)} · P95 ${metrics.latency.p95_ms.toFixed(1)} мс`;
    const rows = Object.entries(metrics.classes).map(([name, values]) => {
      const row = document.createElement("tr");
      row.insertCell().textContent = labels[name] ?? name;
      row.insertCell().textContent = values.ap50_95.toFixed(3);
      return row;
    });
    byId("per-class").replaceChildren(...rows);
  }
  controls();
}

async function refresh() {
  try {
    const data = await request();
    connected = true;
    show(data);
  } catch {
    connected = false;
    message("Не удалось получить состояние. Проверьте локальный сервер.");
    controls();
  }
}

async function act(task) {
  if (sending) return;
  sending = true;
  controls();
  message();
  try {
    await task();
    await refresh();
  } catch (error) {
    message(error.message);
  } finally {
    sending = false;
    controls();
  }
}

byId("job-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const options = {epochs: Number(byId("epochs").value), batch: Number(byId("batch").value)};
  if (byId("pilot").checked) Object.assign(options, {train_limit: 512, val_limit: 192});
  act(() => request("", options));
});
byId("pilot").addEventListener("change", (event) => {
  byId("pilot-hint").hidden = !event.target.checked;
  byId("epochs").value = event.target.checked ? 1 : 12;
});
byId("cancel-job").addEventListener("click", () => {
  if (!job) return;
  act(async () => {
    await request(`/${job.id}/cancel`, {});
    stopping = true;
  });
});

async function poll() {
  if (!sending) await refresh();
  setTimeout(poll, 1200);
}
poll();
