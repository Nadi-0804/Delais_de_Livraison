const PRESETS = {
  eleve: {
    bloc_entrepot: "D",
    mode_expedition: "Avion",
    cout_produit: 177,
    achats_precedents: 3,
    importance_produit: "faible",
    rabais_offert: 44,
    poids_colis_g: 1233,
  },
  modere: {
    bloc_entrepot: "A",
    mode_expedition: "Route",
    cout_produit: 210,
    achats_precedents: 3,
    importance_produit: "moyenne",
    rabais_offert: 10,
    poids_colis_g: 3600,
  },
  faible: {
    bloc_entrepot: "F",
    mode_expedition: "Bateau",
    cout_produit: 250,
    achats_precedents: 6,
    importance_produit: "faible",
    rabais_offert: 2,
    poids_colis_g: 5500,
  },
};

const HISTORY_KEY = "shopexpress_pages_history_v2";
const ARC_LENGTH = 245.04; // pi * 78

let MODEL_WEIGHTS = null;

function $(id) {
  return document.getElementById(id);
}

function getFormPayload() {
  return {
    bloc_entrepot: $("bloc_entrepot").value,
    mode_expedition: $("mode_expedition").value,
    cout_produit: parseFloat($("cout_produit").value),
    achats_precedents: parseInt($("achats_precedents").value, 10),
    importance_produit: $("importance_produit").value,
    rabais_offert: parseFloat($("rabais_offert").value),
    poids_colis_g: parseFloat($("poids_colis_g").value),
  };
}

function validatePayload(p) {
  if (!["A", "B", "C", "D", "F"].includes(p.bloc_entrepot)) return "Bloc d'entrepôt invalide (A, B, C, D ou F).";
  if (!["Avion", "Route", "Bateau"].includes(p.mode_expedition)) return "Mode d'expédition invalide.";
  if (!["faible", "moyenne", "élevée"].includes(p.importance_produit)) return "Importance du produit invalide.";
  if (Number.isNaN(p.cout_produit) || p.cout_produit <= 0 || p.cout_produit > 10000)
    return "Le coût du produit doit être strictement positif.";
  if (Number.isNaN(p.achats_precedents) || p.achats_precedents < 0 || p.achats_precedents > 100)
    return "Achats précédents doit être entre 0 et 100.";
  if (Number.isNaN(p.rabais_offert) || p.rabais_offert < 0 || p.rabais_offert > 100)
    return "Le rabais accordé doit être entre 0 et 100 %.";
  if (Number.isNaN(p.poids_colis_g) || p.poids_colis_g <= 0 || p.poids_colis_g > 50000)
    return "Le poids du colis (g) doit être strictement positif.";
  return null;
}

function predictEmbedded(payload, w) {
  const xVec = [];
  for (let i = 0; i < w.numeric_features.length; i++) {
    const col = w.numeric_features[i];
    const val = Number(payload[col]);
    xVec.push((val - w.scaler_mean[i]) / w.scaler_scale[i]);
  }
  for (let i = 0; i < w.categorical_features.length; i++) {
    const col = w.categorical_features[i];
    const val = String(payload[col]);
    for (const cat of w.onehot_categories[i]) {
      xVec.push(val === cat ? 1.0 : 0.0);
    }
  }

  let z = w.intercept;
  for (let i = 0; i < w.coef.length; i++) {
    z += w.coef[i] * xVec[i];
  }
  const prob = 1.0 / (1.0 + Math.exp(-z));
  const clamped = Math.max(0.0, Math.min(1.0, prob));
  const threshold = w.decision_threshold;
  const predClass = clamped >= threshold ? 1 : 0;

  let riskLevel = "Faible";
  let recommendations = ["Traitement standard : aucune action corrective immédiate requise."];
  if (clamped >= 0.7) {
    riskLevel = "Élevé";
    recommendations = [
      "Aviser proactivement le client d'un risque élevé de retard.",
      "Prioriser la préparation et l'expédition du colis.",
      "Vérifier la disponibilité du transporteur et prévoir un suivi renforcé.",
    ];
  } else if (clamped >= threshold) {
    riskLevel = "Modéré";
    recommendations = [
      "Placer la commande sous surveillance dans le tableau de suivi logistique.",
      "Vérifier le créneau d'enlèvement à l'entrepôt d'origine.",
    ];
  }

  return {
    prediction: predClass,
    label: predClass === 1 ? "En retard" : "À temps",
    delay_probability: Number(clamped.toFixed(4)),
    delay_risk_percent: Number((clamped * 100.0).toFixed(2)),
    risk_level: riskLevel,
    decision_threshold: Number(threshold.toFixed(4)),
    recommendations,
    model_version: w.model_version,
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

function riskStyle(riskLevel) {
  if (riskLevel === "Élevé") {
    return {
      stroke: "var(--danger-accent)",
      track: "var(--danger-track)",
      eta: "4 – 7 jours",
      desc: "Cette commande présente une forte probabilité d'arriver en retard selon notre modèle.",
    };
  }
  if (riskLevel === "Modéré") {
    return {
      stroke: "var(--warn-accent)",
      track: "var(--warn-track)",
      eta: "2 – 4 jours",
      desc: "Cette commande dépasse le seuil d'alerte (44,06 %) et mérite un suivi logistique attentif.",
    };
  }
  return {
    stroke: "var(--ok-accent)",
    track: "var(--ok-track)",
    eta: "1 – 2 jours",
    desc: "Cette commande présente une faible probabilité de retard et devrait arriver à temps.",
  };
}

function updateGauge(percent, riskLevel) {
  const clamped = Math.max(0, Math.min(100, Number(percent) || 0));
  const offset = ARC_LENGTH * (1 - clamped / 100);
  const style = riskStyle(riskLevel);

  $("gauge-bg").style.stroke = style.track;
  const fill = $("gauge-fill");
  fill.style.stroke = style.stroke;
  fill.style.strokeDasharray = `${ARC_LENGTH}`;
  fill.style.strokeDashoffset = `${offset}`;

  $("gauge-value").textContent = `${Math.round(clamped * 10) / 10}`.replace(".", ",") + " %";
  $("eta-window").textContent = style.eta;
}

function renderPrediction(data, payload, latencyMs) {
  updateGauge(data.delay_risk_percent, data.risk_level);

  const cls = riskClass(data.risk_level);
  const style = riskStyle(data.risk_level);
  const alertBox = $("alert-box");
  alertBox.className = `alert-box ${cls}`;

  $("alert-title").textContent = `Risque de retard : ${data.risk_level.toUpperCase()}`;
  $("alert-desc").textContent = style.desc;

  const recoList = $("reco-list");
  recoList.innerHTML = "";
  (data.recommendations || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    recoList.appendChild(li);
  });

  $("detail-label").textContent = data.label;
  $("detail-prob").textContent = `${data.delay_risk_percent.toFixed(2).replace(".", ",")} % (${data.delay_probability})`;
  $("detail-threshold").textContent = `${(data.decision_threshold * 100).toFixed(2).replace(".", ",")} % (${data.decision_threshold})`;
  const marginEl = $("detail-margin");
  if (marginEl) {
    const diffPts = data.delay_risk_percent - data.decision_threshold * 100;
    const sign = diffPts >= 0 ? "+" : "−";
    marginEl.textContent = `${sign}${Math.abs(diffPts).toFixed(2).replace(".", ",")} pts (${diffPts >= 0 ? "au-dessus du seuil" : "sous le seuil"})`;
    marginEl.style.color = diffPts >= 0 ? "var(--danger-text)" : "var(--ok-text)";
  }
  $("detail-version").textContent = `v${data.model_version} (embarqué)`;
  $("detail-latency").textContent = `${Math.max(1, Math.round(latencyMs))} ms`;
  $("detail-summary").textContent = `Bloc ${payload.bloc_entrepot} • ${payload.mode_expedition} • Rabais ${payload.rabais_offert} % • ${payload.poids_colis_g} g`;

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
  localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 40)));
  renderHistoryTables();
}

function buildRowsHtml(list) {
  if (!list.length) {
    return `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">Aucune prédiction enregistrée pour le moment.</td></tr>`;
  }
  return list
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

function actionBadgeForRisk(riskLevel) {
  if (riskLevel === "Élevé") return `<span class="badge high">Prioriser &amp; prévenir</span>`;
  if (riskLevel === "Modéré") return `<span class="badge medium">Suivi transporteur</span>`;
  return `<span class="badge low">Circuit standard</span>`;
}

function buildDashRowsHtml(list) {
  if (!list.length) {
    return `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">Aucune commande évaluée dans cette session pour le moment.</td></tr>`;
  }
  return list
    .map(
      (item) => `
      <tr>
        <td>${item.time}</td>
        <td>Bloc ${item.bloc_entrepot}</td>
        <td>${item.mode_expedition}</td>
        <td>${item.rabais_offert} %</td>
        <td>${item.poids_colis_g} g</td>
        <td><strong>${Number(item.delay_risk_percent).toFixed(1).replace(".", ",")} %</strong></td>
        <td>${actionBadgeForRisk(item.risk_level)}</td>
      </tr>`
    )
    .join("");
}

function updateDashboardDonut(list) {
  const high = list.filter((x) => x.risk_level === "Élevé").length;
  const med = list.filter((x) => x.risk_level === "Modéré").length;
  const low = list.filter((x) => x.risk_level !== "Élevé" && x.risk_level !== "Modéré").length;
  const total = list.length;

  if ($("dash-high-count")) $("dash-high-count").textContent = String(high);
  if ($("dash-med-count")) $("dash-med-count").textContent = String(med);
  if ($("dash-low-count")) $("dash-low-count").textContent = String(low);
  if ($("donut-total")) $("donut-total").textContent = String(total);

  const C = 326.73; // 2 * pi * 52
  const segHigh = total ? (high / total) * C : 0;
  const segMed = total ? (med / total) * C : 0;
  const segLow = total ? (low / total) * C : 0;

  if ($("donut-high")) {
    $("donut-high").setAttribute("stroke-dasharray", `${segHigh.toFixed(2)} ${C}`);
    $("donut-high").setAttribute("stroke-dashoffset", "0");
  }
  if ($("donut-med")) {
    $("donut-med").setAttribute("stroke-dasharray", `${segMed.toFixed(2)} ${C}`);
    $("donut-med").setAttribute("stroke-dashoffset", `${(-segHigh).toFixed(2)}`);
  }
  if ($("donut-low")) {
    $("donut-low").setAttribute("stroke-dasharray", `${segLow.toFixed(2)} ${C}`);
    $("donut-low").setAttribute("stroke-dashoffset", `${(-(segHigh + segMed)).toFixed(2)}`);
  }
}

function renderHistoryTables(filterText = "") {
  const list = loadHistory();
  const q = filterText.trim().toLowerCase();
  const filtered = q
    ? list.filter((it) =>
        `${it.bloc_entrepot} ${it.mode_expedition} ${it.label} ${it.risk_level} ${it.rabais_offert} ${it.poids_colis_g}`
          .toLowerCase()
          .includes(q)
      )
    : list;

  $("history-tbody").innerHTML = buildRowsHtml(filtered);
  $("dash-recent-tbody").innerHTML = buildDashRowsHtml(list.slice(0, 5));

  $("dash-count").textContent = String(list.length);
  if (list.length) {
    const delayed = list.filter((x) => x.label === "En retard").length;
    $("dash-delayed").textContent = `${Math.round((delayed / list.length) * 100)} %`;
  } else {
    $("dash-delayed").textContent = "0 %";
  }
  updateDashboardDonut(list);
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
      const pct = Math.max(5, Math.round((item.importance / maxVal) * 100));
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

async function initEmbeddedModel() {
  try {
    const res = await fetch("./model_weights.json");
    if (!res.ok) throw new Error("Impossible de charger model_weights.json");
    MODEL_WEIGHTS = await res.json();

    $("status-dot").className = "dot online";
    $("status-text").textContent = `Modèle embarqué • v${MODEL_WEIGHTS.model_version}`;
    $("dash-source").textContent = "EMBARQUÉ";
    $("notif-status").textContent = `Mode embarqué GitHub Pages actif. Poids exacts de la ${MODEL_WEIGHTS.model_name} (v${MODEL_WEIGHTS.model_version}) chargés dans le navigateur.`;

    const m = MODEL_WEIGHTS.test_metrics || {};
    const recallTxt = m.recall_retard ? `${(m.recall_retard * 100).toFixed(2).replace(".", ",")} %` : "84,25 %";
    $("kpi-recall").textContent = recallTxt;
    $("dash-recall").textContent = recallTxt;
    $("kpi-f1").textContent = m.f1_retard ? `${(m.f1_retard * 100).toFixed(2).replace(".", ",")} %` : "71,90 %";
    $("kpi-auc").textContent = m.roc_auc ? `${(m.roc_auc * 100).toFixed(2).replace(".", ",")} %` : "71,24 %";
    $("kpi-threshold").textContent = `${(MODEL_WEIGHTS.decision_threshold * 100).toFixed(2).replace(".", ",")} %`;

    $("meta-algo").textContent = MODEL_WEIGHTS.model_name;
    $("meta-source").textContent = "EMBARQUÉ (poids exacts MLflow -> GitHub Pages)";
    $("meta-dataset").textContent = `${MODEL_WEIGHTS.dataset_version} (${MODEL_WEIGHTS.features.length} variables en français)`;
    $("meta-policy").textContent = MODEL_WEIGHTS.threshold_policy;
    $("meta-features").textContent = MODEL_WEIGHTS.features.join(", ");

    renderShapBars("shap-model-bars", MODEL_WEIGHTS.top_shap_features);

    submitPrediction();
  } catch (err) {
    $("status-dot").className = "dot offline";
    $("status-text").textContent = "Erreur chargement modèle";
    showError("Impossible de charger les poids du modèle (model_weights.json).");
    console.error(err);
  }
}

function submitPrediction(event) {
  if (event) event.preventDefault();
  hideError();
  if (!MODEL_WEIGHTS) return;

  const payload = getFormPayload();
  const validationError = validatePayload(payload);
  if (validationError) {
    showError(validationError);
    return;
  }

  const t0 = performance.now();
  const result = predictEmbedded(payload, MODEL_WEIGHTS);
  const elapsed = performance.now() - t0;
  renderPrediction(result, payload, elapsed);
}

function switchView(viewName) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn[data-view]").forEach((b) => b.classList.remove("active"));
  const target = $(`view-${viewName}`);
  if (target) target.classList.add("active");
  const nav = document.querySelector(`.nav-btn[data-view="${viewName}"]`);
  if (nav) nav.classList.add("active");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function switchResultTab(tabName) {
  document.querySelectorAll(".panel-tab").forEach((b) => b.classList.remove("active"));
  document.querySelector(`.panel-tab[data-tab="${tabName}"]`).classList.add("active");
  $("tab-resultat").style.display = tabName === "resultat" ? "block" : "none";
  $("tab-details").style.display = tabName === "details" ? "block" : "none";
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-btn[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });
  $("promo-guide-btn").addEventListener("click", () => switchView("guide"));

  document.querySelectorAll("[data-try-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.tryPreset);
      switchView("prediction");
      switchResultTab("resultat");
      submitPrediction();
    });
  });

  document.querySelectorAll(".panel-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchResultTab(btn.dataset.tab));
  });
  $("open-details-btn").addEventListener("click", () => switchResultTab("details"));

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      switchResultTab("resultat");
      submitPrediction();
    });
  });

  $("predict-form").addEventListener("submit", submitPrediction);
  $("reset-btn").addEventListener("click", () => applyPreset("eleve"));

  $("clear-history-btn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistoryTables();
  });

  $("global-search").addEventListener("input", (e) => {
    const val = e.target.value.trim().toLowerCase();
    if (val === "guide" || val === "aide") {
      switchView("guide");
      return;
    }
    renderHistoryTables(val);
  });

  $("bell-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    $("notif-popover").classList.toggle("open");
  });
  document.addEventListener("click", () => $("notif-popover").classList.remove("open"));

  $("theme-btn").addEventListener("click", () => {
    const isDark = document.body.classList.toggle("dark");
    $("theme-label").textContent = isDark ? "Mode sombre" : "Mode clair";
  });

  applyPreset("eleve");
  renderHistoryTables();
  initEmbeddedModel();
});
