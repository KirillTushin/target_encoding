"use strict";

const byId = id => document.getElementById(id);
const menu = byId("menu");
function toggleMenu(open) {
  menu.setAttribute("aria-expanded", String(open));
  byId("sections").classList.toggle("open", open);
}

function showPage() {
  const target = byId(location.hash.slice(1)) || byId("start");
  const current = target.closest("article") || byId("start");
  document.querySelectorAll("article").forEach(page => { page.hidden = page !== current; });
  document.querySelectorAll("nav a").forEach(link => {
    if (link.hash === "#" + current.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.title = (current.querySelector("h1")?.textContent || "License") + " · Library guide";
  toggleMenu(false);
  if (target === current) window.scrollTo(0, 0);
  else target.scrollIntoView();
}
menu.addEventListener("click", () => toggleMenu(menu.getAttribute("aria-expanded") !== "true"));
document.querySelector("nav").addEventListener("click", () => toggleMenu(false));
window.addEventListener("hashchange", showPage);

function drawMeans() {
  const alpha = Number(byId("alpha").value);
  const mean = 4 / 6;
  byId("weight").value = alpha;
  const rows = [["Rome", 1, 3], ["Paris", 3, 3], ["Tokyo", 0, 0]];
  byId("cities").replaceChildren();
  for (const [name, purchases, visits] of rows) {
    const rate = visits ? (purchases + alpha * mean) / (visits + alpha) : mean;
    const row = document.createElement("div");
    row.className = "city";
    const count = visits ? purchases + " / " + visits : "unseen";
    row.innerHTML = `<strong>${name}</strong><span>${count}</span>
      <div class="track"><div class="fill" style="width:${rate * 100}%"></div></div>
      <b>${(100 * rate).toFixed(1)}%</b>`;
    byId("cities").append(row);
  }
  byId("calculation").textContent =
    `Rome = (1 + ${alpha} × 4/6) / (3 + ${alpha}) = ${((1 + alpha * mean) / (3 + alpha)).toFixed(3)}. Tokyo always gets the training mean.`;
}
byId("alpha").addEventListener("input", drawMeans);
byId("reset").addEventListener("click", () => { byId("alpha").value = 2; drawMeans(); });

const tasks = JSON.parse(byId("scores").textContent);
const dataset = byId("dataset");
const method = byId("method");
Object.keys(tasks).sort((a, b) => a.localeCompare(b)).forEach(name => {
  dataset.add(new Option(name.replaceAll("_", " "), name));
});
dataset.value = "credit-g";

function wins(task, key, budget, system) {
  const other = task[budget][system].score;
  return task.metric === "auc" ? task[key] > other : task[key] < other;
}

function drawScores() {
  const task = tasks[dataset.value];
  const budget = byId("budget").value;
  const key = method.value;
  const systems = Object.keys(task[budget]);
  const higher = task.metric === "auc";
  const label = {auc: "ROC AUC ↑", neg_rmse: "RMSE ↓", neg_logloss: "Log loss ↓"};
  byId("metric").textContent = label[task.metric];
  byId("openml").textContent = dataset.value.replaceAll("_", " ") + " on OpenML ↗";
  byId("openml").href = "https://www.openml.org/t/" + task.id;
  const local = method.selectedOptions[0].textContent;
  const beaten = systems.filter(s => wins(task, key, budget, s)).length;
  byId("result").textContent = local + " beat " + beaten + " of 4 systems on this task.";
  const rows = [{name: local, score: task[key], folds: "—", count: "—"}];
  for (const name of systems) {
    const ref = task[budget][name];
    const total = Object.values(tasks).filter(t => wins(t, key, budget, name)).length;
    rows.push({name, score: ref.score, folds: ref[key] + " / 10", count: total + " / 30"});
  }
  rows.sort((a, b) => (higher ? -1 : 1) * (a.score - b.score));
  const table = byId("ranking");
  table.replaceChildren();
  for (const {name, score, folds, count} of rows) {
    const row = table.insertRow();
    if (name === local) row.className = "highlight";
    const formatted = score.toLocaleString("en-US", {maximumFractionDigits: 5, minimumFractionDigits: 3});
    for (const value of [name, formatted, folds, count]) row.insertCell().textContent = value;
  }
}
document.querySelectorAll(".filters select").forEach(field => field.addEventListener("change", drawScores));
drawMeans();
drawScores();
showPage();
