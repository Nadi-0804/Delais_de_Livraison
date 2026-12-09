const PRESETS = {
  eleve: {
    bloc_entrepot: "D",
    mode_expedition: "Avion",
    appels_service_client: 4,
    note_client: 2,
    cout_produit: 177,
    achats_precedents: 3,
    importance_produit: "faible",
    genre: "F",
    rabais_offert: 44,
    poids_colis_g: 1233,
  },
  modere: {
    bloc_entrepot: "A",
    mode_expedition: "Route",
    appels_service_client: 4,
    note_client: 3,
    cout_produit: 210,
    achats_precedents: 3,
    importance_produit: "moyenne",
    genre: "F",
    rabais_offert: 10,
    poids_colis_g: 3600,
  },
  faible: {
    bloc_entrepot: "F",
    mode_expedition: "Bateau",
    appels_service_client: 6,
    note_client: 3,
    cout_produit: 250,
    achats_precedents: 5,
    importance_produit: "faible",
    genre: "M",
    rabais_offert: 2,
    poids_colis_g: 5200,
  },
};

const HISTORY_KEY = "shopexpress_history_v1";
const ARC_LENGTH = 251.2; // demi-cercle r=80 (pi * 80)

let modelInfoCache = null;

function $(id) {
  return document.getElementById(id);
}

function getFormPayload() {
  return {
    bloc_entrepot: $("bloc_entrepot").value,
    mode_expedition: $("mode_expedition").value,
    appels_service_client: parseInt($("appels_service_client").value, 10),
    note_client: parseInt($("note_client").value, 10),
    cout_produit: parseFloat($("cout_produit").value),
    achats_precedents: parseInt($("achats_precedents").value, 10),
    importance_produit: $("importance_produit").value,
    genre: $("genre").value,
    rabais_offert: parseFloat($("rabais_offert").value),
    poids_colis_g: parseFloat($("poids_colis_g").value),
  };
}

function applyPreset(name) {
  const data = PRESETS[name];
  if (!data) return;
  Object.entries(data).forEach(([key, val]) => {
    const el = $(key);
    if (el) el.value = val;
  });
  hideError();
}

function showError(msg) {
  const box = $("error-banner");
  box.textContent = msg;
  box.style.display = "block";
}

function hideError() {
  $("error-banner").style.display = "none";
}

function riskClass(riskLevel) {
  if (riskLevel === "Élevé") return "high";
  if (riskLevel === "Modéré") return "medium";
  return "low";
}

function riskColor(riskLevel) {
  if (riskLevel === "Élevé") return "#ef4444";
  if (riskLevel === "Modéré") return "#f59e0b";
  return "#10b981";
}

function updateGauge(percent, riskLevel) {
  const clamped = Math.max(0, Math.min(100, Number(percent) || 0));
  const offset = ARC_LENGTH * (1 - clamped / 100);
  const arc = $("gauge-fill");
  arc.style.strokeDasharray = `${ARC_LENGTH}`;
  arc.style.strokeDashoffset = `${offset}`;
  arc.style.stroke = riskColor(riskLevel);
  $("gauge-value").textContent = `${clamped.toFixed(1).replace(".", ",")} %`;
}

function renderPrediction(data, payload, latencyMs) {
  updateGauge(data.delay_risk_percent, data.risk_level);

  const cls = riskClass(data.risk_level);
  const alertBox = $("alert-box");
  alertBox.className = `alert-box ${cls}`;

  const verdictText =
    data.prediction === 1
      ? `Verdict : En retard (probabilité ≥ ${(data.decision_threshold * 100).toFixed(2).replace(".", ",")} %).`
      : `Verdict : Livraison à temps (probabilité < ${(data.decision_threshold * 100).toFixed(2).replace(".", ",")} %).`;

  $("alert-title").textContent = `Risque de retard : ${data.risk_level.toUpperCase()}`;
  $("alert-desc").textContent = verdictText;

  const recoList = $("reco-list");
  recoList.innerHTML = "";
  (data.recommendations || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    recoList.appendChild(li);
  });

  // Onglet Détails
  $("detail-label").textContent = data.label;
  $("detail-prob").textContent = `${data.delay_risk_percent.toFixed(2).replace(".", ",")} % (${data.delay_probability})`;
  $("detail-threshold").textContent = `${(data.decision_threshold * 100).toFixed(2).replace(".", ",")} % (${data.decision_threshold})`;
  $("detail-version").textContent = `v${data.model_version}`;
  $("detail-latency").textContent = `${Math.round(latencyMs)} ms`;
  $("detail-summary").textContent = `Entrepôt ${payload.bloc_entrepot} • ${payload.mode_expedition} • Rabais ${payload.rabais_offert} % • ${payload.poids_colis_g} g`;

  saveToHistory({
    time: new Date().toLocaleTimeString("fr-CA", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    bloc_entrepot: payload.bloc_entrepot,
    mode_expedition: payload.mode_expedition,
    rabais_offert: payload.rabais_offert,
    poids_colis_g: payload.poids_colis_g,
    delay_risk_percent: data.delay_risk_percent,
    label: data.label,
    risk_level: data.risk_level,
  });
}

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveToHistory(entry) {
  const list = loadHistory();
  list.unshift(entry);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 30)));
  renderHistoryTable();
}

function renderHistoryTable() {
  const tbody = $("history-tbody");
  const list = loadHistory();
  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">Aucune prédiction enregistrée pour le moment. Lancez une prédiction dans l'onglet Prédiction.</td></tr>`;
    return;
  }
  tbody.innerHTML = list
    .map(
      (item) => `
      <tr>
        <td>${item.time}</td>
        <td>Bloc ${item.bloc_entrepot}</td>
        <td>${item.mode_expedition}</td>
        <td>${item.rabais_offert} %</td>
        <td>${item.poids_colis_g} g</td>
        <td><strong>${Number(item.delay_risk_percent).toFixed(1).replace(".", ",")} %</strong></td>
        <td><span class="badge ${riskClass(item.risk_level)}">${item.label} (${item.risk_level})</span></td>
      </tr>`
    )
    .join("");
}

function renderShapBars(containerId, items) {
  const container = $(containerId);
  if (!container) return;
  if (!items || !items.length) {
    container.innerHTML = `<p style="font-size:0.84rem;color:var(--text-muted);">Données SHAP non disponibles.</p>`;
    return;
  }
  const maxVal = Math.max(...items.map((i) => i.importance), 0.001);
  container.innerHTML = items
    .map((item) => {
      const pct = Math.max(4, Math.round((item.importance / maxVal) * 100));
      return `
        <div class="shap-item">
          <div class="shap-label">
            <span>${item.variable}</span>
            <span>${item.importance.toFixed(4)}</span>
          </div>
          <div class="shap-track"><div class="shap-bar" style="width:${pct}%"></div></div>
        </div>`;
    })
    .join("");
}

async function checkApiStatus() {
  try {
    const res = await fetch("/ready");
    if (!res.ok) throw new Error("API non prête");
    const ready = await res.json();
    $("status-dot").className = "dot online";
    $("status-text").textContent = `API active • Modèle ${String(ready.model_source || "MLflow").toUpperCase()} v${ready.model_version}`;
  } catch {
    $("status-dot").className = "dot offline";
    $("status-text").textContent = "API indisponible";
  }
}

async function loadModelInfo() {
  try {
    const res = await fetch("/model-info");
    if (!res.ok) return;
    const info = await res.json();
    modelInfoCache = info;

    const m = info.test_metrics || {};
    $("kpi-recall").textContent = m.recall_retard ? `${(m.recall_retard * 100).toFixed(2).replace(".", ",")} %` : "84,25 %";
    $("kpi-f1").textContent = m.f1_retard ? `${(m.f1_retard * 100).toFixed(2).replace(".", ",")} %` : "71,90 %";
    $("kpi-auc").textContent = m.roc_auc ? `${(m.roc_auc * 100).toFixed(2).replace(".", ",")} %` : "71,24 %";
    $("kpi-threshold").textContent = `${(info.decision_threshold * 100).toFixed(2).replace(".", ",")} %`;

    $("meta-algo").textContent = info.model_name;
    $("meta-source").textContent = String(info.model_source || "mlflow").toUpperCase();
    $("meta-dataset").textContent = `${info.dataset_version} (${info.features.length} variables en français)`;
    $("meta-policy").textContent = info.threshold_policy;
    $("meta-features").textContent = info.features.join(", ");

    renderShapBars("shap-details-bars", info.top_shap_features);
    renderShapBars("shap-model-bars", info.top_shap_features);
  } catch (err) {
    console.error("Erreur lors du chargement de /model-info:", err);
  }
}

async function submitPrediction(event) {
  if (event) event.preventDefault();
  hideError();

  const btn = $("predict-btn");
  btn.disabled = true;
  btn.textContent = "Analyse en cours...";

  const payload = getFormPayload();
  const t0 = performance.now();

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const elapsed = performance.now() - t0;
    const body = await res.json();

    if (!res.ok) {
      const detailMsg =
        body.details && body.details.length
          ? `${body.message} (${body.details[0].loc.slice(-1)[0]} : ${body.details[0].msg})`
          : body.detail || body.message || "Erreur lors de la prédiction.";
      showError(detailMsg);
      return;
    }

    renderPrediction(body, payload, elapsed);
  } catch {
    showError("Impossible de contacter l'API /predict. Vérifiez que le serveur tourne.");
  } finally {
    btn.disabled = false;
    btn.innerHTML = "✨ Prédire le risque de retard &rsaquo;";
  }
}

function switchView(viewName) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn[data-view]").forEach((b) => b.classList.remove("active"));
  const target = $(`view-${viewName}`);
  if (target) target.classList.add("active");
  const nav = document.querySelector(`.nav-btn[data-view="${viewName}"]`);
  if (nav) nav.classList.add("active");
}

function switchResultTab(tabName) {
  document.querySelectorAll(".panel-tab").forEach((b) => b.classList.remove("active"));
  document.querySelector(`.panel-tab[data-tab="${tabName}"]`).classList.add("active");
  $("tab-resultat").style.display = tabName === "resultat" ? "block" : "none";
  $("tab-details").style.display = tabName === "details" ? "block" : "none";
}

document.addEventListener("DOMContentLoaded", () => {
  // Navigation
  document.querySelectorAll(".nav-btn[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // Onglets Résultat / Détails
  document.querySelectorAll(".panel-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchResultTab(btn.dataset.tab));
  });
  $("open-details-btn").addEventListener("click", () => switchResultTab("details"));

  // Presets
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      submitPrediction();
    });
  });

  // Formulaire
  $("predict-form").addEventListener("submit", submitPrediction);
  $("reset-btn").addEventListener("click", () => {
    applyPreset("eleve");
  });

  // Historique
  $("clear-history-btn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistoryTable();
  });

  // Thème clair / sombre
  $("theme-btn").addEventListener("click", () => {
    const isDark = document.body.classList.toggle("dark");
    $("theme-btn").textContent = isDark ? "☀️ Mode clair" : "🌙 Mode sombre";
  });

  // Initialisation
  applyPreset("eleve");
  renderHistoryTable();
  checkApiStatus();
  loadModelInfo();
  submitPrediction();
});
