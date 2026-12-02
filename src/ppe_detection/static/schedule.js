const byId = (id) => document.getElementById(id);
const form = byId("schedule-form");
let loaded = false;
let saving = false;

function message(text, error = false) {
  byId("message").textContent = text;
  byId("message").classList.toggle("error", error);
}

async function request(options) {
  const response = await fetch("/api/schedule", options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Не удалось получить расписание.");
  return data;
}

function show({schedule, online, state}) {
  if (!loaded) {
    byId("weekday").value = schedule.weekday;
    byId("time").value = [schedule.hour, schedule.minute].map(n => String(n).padStart(2, "0")).join(":");
    byId("timezone").value = schedule.timezone;
    byId("minimum").value = schedule.minimum;
    loaded = true;
  }
  const format = new Intl.DateTimeFormat("ru", {
    dateStyle: "medium", timeStyle: "short", timeZone: schedule.timezone,
  });
  const timestamp = (value) => value ? format.format(new Date(value)) : "—";
  byId("scheduler-status").textContent = online ? "Служба работает" : "Служба не запущена";
  byId("next-check").textContent = timestamp(state.retry_at ?? state.next_due);
  byId("last-event").textContent = state.last?.message ?? "—";
  const history = (state.history ?? []).map(event => {
    const row = document.createElement("tr");
    row.insertCell().textContent = timestamp(event.at);
    row.insertCell().textContent = event.message;
    return row;
  });
  byId("history").replaceChildren(...history);
  byId("history-table").hidden = !history.length;
  byId("history-empty").hidden = !!history.length;
  byId("save-schedule").disabled = saving;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (saving) return;
  saving = true;
  byId("save-schedule").disabled = true;
  const [hour, minute] = byId("time").value.split(":").map(Number);
  const payload = {
    weekday: Number(byId("weekday").value), hour, minute,
    timezone: byId("timezone").value.trim(), minimum: Number(byId("minimum").value),
  };
  try {
    show(await request({
      method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    }));
    message("Расписание сохранено.");
  } catch (error) {
    message(error.message, true);
  } finally {
    saving = false;
    byId("save-schedule").disabled = false;
  }
});

async function poll() {
  try {
    if (!saving) show(await request());
  } catch {
    byId("scheduler-status").textContent = "Состояние недоступно";
  }
  setTimeout(poll, 3000);
}
poll();
