/* ============================================================================
 * ShopExpress Radar — Portail d'authentification & contrôle d'accès par rôle
 * 3 profils métiers :
 *   - client     (Service à la clientèle)       : Prédiction, Historique, Guide
 *   - logistique (Équipe Logistique / Entrepôt) : Tableau de bord, Prédiction (+ Détails), Historique, Guide
 *   - ia         (Équipe IA / Analyste)         : Accès complet (+ Analyse SHAP & API/GitHub)
 * ============================================================================ */

(function () {
  const USERS_KEY = "shopexpress_radar_users_v2";
  const SESSION_KEY = "shopexpress_radar_session_v1";
  const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

  const ROLE_CONFIG = {
    client: {
      key: "client",
      label: "Service à la clientèle",
      shortLabel: "Vue Service client",
      previewText: "Accès : Prédiction, Historique et Guide (vue simple orientée communication client).",
      accessSummary: "Modules actifs : Prédiction, Historique et Guide d'utilisation.",
      actionNote: "Priorité Service client : prévenez le client avant l'échéance prévue en cas de risque modéré ou élevé.",
      allowedViews: ["prediction", "historique", "guide"],
      defaultView: "prediction",
    },
    logistique: {
      key: "logistique",
      label: "Équipe Logistique / Entrepôt",
      shortLabel: "Vue Logistique",
      previewText: "Accès : Tableau de bord, Prédiction (+ Détails), Historique et Guide (suivi opérationnel).",
      accessSummary: "Modules actifs : Tableau de bord, Prédiction (+ Détails), Historique et Guide.",
      actionNote: "Priorité Entrepôt : priorisez la préparation des colis à risque élevé et confirmez le créneau transporteur.",
      allowedViews: ["dashboard", "prediction", "historique", "guide"],
      defaultView: "prediction",
    },
    ia: {
      key: "ia",
      label: "Équipe IA / Analyste",
      shortLabel: "Accès complet IA",
      previewText: "Accès complet : toutes les vues + Analyse des données (SHAP) et API technique.",
      accessSummary: "Accès complet : toutes les vues, Analyse des données (SHAP) et API/Dépôt technique.",
      actionNote: "Vue Analyste IA : surveillez la probabilité vs le seuil 44,06 % et explorez les facteurs SHAP.",
      allowedViews: ["dashboard", "prediction", "analyse", "historique", "guide"],
      defaultView: "prediction",
    },
  };

  function el(id) {
    return document.getElementById(id);
  }

  function resolveRoleKey(roleStr) {
    const raw = String(roleStr || "").toLowerCase();
    if (raw.includes("client")) return "client";
    if (raw.includes("logist") || raw.includes("entrep") || raw.includes("expéd") || raw.includes("exped")) {
      return "logistique";
    }
    return "ia";
  }

  async function hashPassword(password) {
    const salted = `ShopExpressRadar::2026::${password}`;
    if (window.crypto && window.crypto.subtle) {
      const data = new TextEncoder().encode(salted);
      const digest = await window.crypto.subtle.digest("SHA-256", data);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
    }
    let h1 = 0xdeadbeef;
    let h2 = 0x41c6ce57;
    for (let i = 0; i < salted.length; i++) {
      const ch = salted.charCodeAt(i);
      h1 = Math.imul(h1 ^ ch, 2654435761);
      h2 = Math.imul(h2 ^ ch, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    return (h2 >>> 0).toString(16).padStart(8, "0") + (h1 >>> 0).toString(16).padStart(8, "0");
  }

  function loadUsers() {
    try {
      const raw = localStorage.getItem(USERS_KEY);
      if (raw) return JSON.parse(raw);
      // Migration douce depuis v1 si présent
      const legacy = localStorage.getItem("shopexpress_radar_users_v1");
      return legacy ? JSON.parse(legacy) : [];
    } catch {
      return [];
    }
  }

  function saveUsers(users) {
    localStorage.setItem(USERS_KEY, JSON.stringify(users));
  }

  // Empreinte SHA-256 salée des comptes de démonstration préconfigurés (aucun mot de passe en clair dans le dépôt)
  const DEFAULT_ACCOUNT_HASH = "1c2881265acede184c41af5d0eb175f9900d011d97dc9e683e40359e9678bf54";

  async function ensureDefaultAccounts() {
    const users = loadUsers();
    const defaults = [
      {
        name: "Nadia Rachelle Gouroubera",
        email: "nadia@shopexpress.ca",
        role: "Équipe IA / Analyste",
        passwordHash: DEFAULT_ACCOUNT_HASH,
      },
      {
        name: "Sokhna Aminata Mbacké",
        email: "aminata@shopexpress.ca",
        role: "Équipe IA / Analyste",
        passwordHash: DEFAULT_ACCOUNT_HASH,
      },
      {
        name: "Marc Tremblay",
        email: "logistique@shopexpress.ca",
        role: "Équipe Logistique / Entrepôt",
        passwordHash: DEFAULT_ACCOUNT_HASH,
      },
      {
        name: "Sophie Gagnon",
        email: "serviceclient@shopexpress.ca",
        role: "Service à la clientèle",
        passwordHash: DEFAULT_ACCOUNT_HASH,
      },
    ];

    let changed = false;
    for (const acc of defaults) {
      const exists = users.some((u) => u.email.toLowerCase() === acc.email);
      if (!exists) {
        users.push({
          name: acc.name,
          email: acc.email,
          role: acc.role,
          roleKey: resolveRoleKey(acc.role),
          passwordHash: acc.passwordHash,
          createdAt: new Date().toISOString(),
        });
        changed = true;
      }
    }
    if (changed) saveUsers(users);
  }

  function getSession() {
    try {
      const raw = localStorage.getItem(SESSION_KEY) || sessionStorage.getItem(SESSION_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function setSession(user, remember) {
    const roleKey = user.roleKey || resolveRoleKey(user.role);
    const cfg = ROLE_CONFIG[roleKey] || ROLE_CONFIG.ia;
    const payload = JSON.stringify({
      name: user.name,
      email: user.email,
      role: cfg.label,
      roleKey: cfg.key,
      loggedInAt: new Date().toISOString(),
    });
    localStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(SESSION_KEY);
    if (remember) {
      localStorage.setItem(SESSION_KEY, payload);
    } else {
      sessionStorage.setItem(SESSION_KEY, payload);
    }
  }

  function clearSession() {
    localStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(SESSION_KEY);
  }

  function computeInitials(fullName) {
    const parts = String(fullName || "SE")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function applyRolePermissions(session) {
    const roleKey = session ? session.roleKey || resolveRoleKey(session.role) : "ia";
    const cfg = ROLE_CONFIG[roleKey] || ROLE_CONFIG.ia;

    // 1. Afficher / masquer tous les éléments déclarés avec data-roles
    document.querySelectorAll("[data-roles]").forEach((node) => {
      const allowed = (node.dataset.roles || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const canSee = allowed.includes(roleKey);
      node.classList.toggle("role-hidden", !canSee);
    });

    // 2. Ajuster les onglets du panneau Résultat / Détails (1 colonne si Service client)
    const tabsWrap = el("result-panel-tabs");
    if (tabsWrap) {
      tabsWrap.classList.toggle("single-tab", roleKey === "client");
    }
    if (roleKey === "client") {
      // S'assurer que l'onglet Résultat est affiché et Détails masqué
      document.querySelectorAll(".panel-tab").forEach((b) => b.classList.remove("active"));
      const resTab = document.querySelector('.panel-tab[data-tab="resultat"]');
      if (resTab) resTab.classList.add("active");
      if (el("tab-resultat")) el("tab-resultat").style.display = "block";
      if (el("tab-details")) el("tab-details").style.display = "none";
    }

    // 3. Mettre à jour le badge de rôle dans la barre latérale et le bandeau d'action
    const sidePill = el("sidebar-role-pill");
    if (sidePill) {
      sidePill.className = `sidebar-role-pill role-${roleKey}`;
    }
    if (el("sidebar-role-label")) el("sidebar-role-label").textContent = cfg.shortLabel;
    if (el("pop-access-summary")) el("pop-access-summary").textContent = cfg.accessSummary;
    if (el("role-action-note")) el("role-action-note").textContent = cfg.actionNote;

    // 4. Vérifier que la vue active est autorisée pour ce rôle, sinon revenir sur Prédiction
    const activeViewEl = document.querySelector(".view.active");
    const activeViewName = activeViewEl ? activeViewEl.id.replace("view-", "") : "prediction";
    if (!cfg.allowedViews.includes(activeViewName)) {
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      document.querySelectorAll(".nav-btn[data-view]").forEach((b) => b.classList.remove("active"));
      const fallbackView = el(`view-${cfg.defaultView}`);
      if (fallbackView) fallbackView.classList.add("active");
      const fallbackNav = document.querySelector(`.nav-btn[data-view="${cfg.defaultView}"]`);
      if (fallbackNav) fallbackNav.classList.add("active");
    }
  }

  function applyUserProfile(session) {
    if (!session) return;
    const roleKey = session.roleKey || resolveRoleKey(session.role);
    const cfg = ROLE_CONFIG[roleKey] || ROLE_CONFIG.ia;
    const initials = computeInitials(session.name);

    if (el("user-avatar")) el("user-avatar").textContent = initials;
    if (el("user-display-name")) el("user-display-name").textContent = session.name;
    if (el("user-display-role")) el("user-display-role").textContent = cfg.label;

    if (el("pop-avatar")) el("pop-avatar").textContent = initials;
    if (el("pop-name")) el("pop-name").textContent = session.name;
    if (el("pop-email")) el("pop-email").textContent = session.email;
    if (el("pop-role")) el("pop-role").textContent = cfg.label;

    applyRolePermissions(session);
  }

  function showAuthAlert(message, type) {
    const box = el("auth-alert");
    if (!box) return;
    box.textContent = message;
    box.className = `auth-alert ${type}`;
  }

  function clearAuthAlert() {
    const box = el("auth-alert");
    if (!box) return;
    box.textContent = "";
    box.className = "auth-alert";
  }

  function updateRolePreview() {
    const sel = el("reg-role");
    const desc = el("reg-role-desc");
    if (!sel || !desc) return;
    const cfg = ROLE_CONFIG[resolveRoleKey(sel.value)] || ROLE_CONFIG.client;
    desc.textContent = cfg.previewText;
  }

  function switchAuthTab(tabName) {
    clearAuthAlert();
    document.querySelectorAll(".auth-tab").forEach((btn) => {
      const active = btn.dataset.authTab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    if (el("login-form")) el("login-form").classList.toggle("active", tabName === "login");
    if (el("register-form")) el("register-form").classList.toggle("active", tabName === "register");
    if (tabName === "register") updateRolePreview();

    const focusTarget = tabName === "login" ? el("login-email") : el("reg-name");
    if (focusTarget) setTimeout(() => focusTarget.focus(), 40);
  }

  function unlockApp(session) {
    applyUserProfile(session);
    document.body.classList.remove("auth-locked");
    clearAuthAlert();
    window.scrollTo({ top: 0 });
  }

  function lockApp(message) {
    clearSession();
    if (el("profile-popover")) el("profile-popover").classList.remove("open");
    if (el("profile-btn")) el("profile-btn").setAttribute("aria-expanded", "false");
    if (el("login-password")) el("login-password").value = "";
    document.body.classList.add("auth-locked");
    switchAuthTab("login");
    if (message) showAuthAlert(message, "success");
  }

  function updatePasswordStrength(pw) {
    const fill = el("pw-strength-fill");
    const label = el("pw-strength-text");
    if (!fill || !label) return;

    if (!pw) {
      fill.style.width = "0%";
      fill.style.background = "transparent";
      label.textContent = "Sécurité : —";
      label.style.color = "var(--text-muted)";
      return;
    }

    let score = 0;
    if (pw.length >= 6) score += 1;
    if (pw.length >= 10) score += 1;
    if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score += 1;
    if (/\d/.test(pw)) score += 1;
    if (/[^A-Za-z0-9]/.test(pw)) score += 1;

    if (score <= 2) {
      fill.style.width = "34%";
      fill.style.background = "var(--danger-accent)";
      label.textContent = "Sécurité : Faible";
      label.style.color = "var(--danger-text)";
    } else if (score === 3) {
      fill.style.width = "68%";
      fill.style.background = "var(--warn-accent)";
      label.textContent = "Sécurité : Moyenne";
      label.style.color = "var(--warn-text)";
    } else {
      fill.style.width = "100%";
      fill.style.background = "var(--ok-accent)";
      label.textContent = "Sécurité : Forte";
      label.style.color = "var(--ok-text)";
    }
  }

  function syncThemeLabels() {
    const isDark = document.body.classList.contains("dark");
    const txt = isDark ? "Mode sombre" : "Mode clair";
    if (el("theme-label")) el("theme-label").textContent = txt;
    if (el("auth-theme-label")) el("auth-theme-label").textContent = txt;
  }

  document.addEventListener("DOMContentLoaded", async () => {
    await ensureDefaultAccounts();
    updateRolePreview();

    const existingSession = getSession();
    if (existingSession) {
      unlockApp(existingSession);
    } else {
      document.body.classList.add("auth-locked");
    }

    if (el("reg-role")) {
      el("reg-role").addEventListener("change", updateRolePreview);
    }

    document.querySelectorAll(".auth-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchAuthTab(btn.dataset.authTab));
    });
    document.querySelectorAll("[data-switch-auth]").forEach((btn) => {
      btn.addEventListener("click", () => switchAuthTab(btn.dataset.switchAuth));
    });

    document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = el(btn.dataset.togglePw);
        if (!input) return;
        const isHidden = input.type === "password";
        input.type = isHidden ? "text" : "password";
        btn.setAttribute("aria-label", isHidden ? "Masquer le mot de passe" : "Afficher le mot de passe");
      });
    });

    if (el("reg-password")) {
      el("reg-password").addEventListener("input", (e) => updatePasswordStrength(e.target.value));
    }

    if (el("auth-theme-btn")) {
      el("auth-theme-btn").addEventListener("click", () => {
        document.body.classList.toggle("dark");
        syncThemeLabels();
      });
    }
    if (el("theme-btn")) {
      el("theme-btn").addEventListener("click", () => setTimeout(syncThemeLabels, 0));
    }

    if (el("login-form")) {
      el("login-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        clearAuthAlert();

        const email = (el("login-email").value || "").trim().toLowerCase();
        const password = el("login-password").value || "";
        const remember = Boolean(el("login-remember") && el("login-remember").checked);

        if (!email || !EMAIL_REGEX.test(email)) {
          showAuthAlert("Veuillez saisir une adresse courriel valide.", "error");
          el("login-email").focus();
          return;
        }
        if (!password) {
          showAuthAlert("Veuillez entrer votre mot de passe.", "error");
          el("login-password").focus();
          return;
        }

        const users = loadUsers();
        const user = users.find((u) => u.email.toLowerCase() === email);
        if (!user) {
          showAuthAlert("Aucun compte trouvé avec cette adresse courriel. Créez un compte via l'onglet Inscription.", "error");
          return;
        }

        const pwHash = await hashPassword(password);
        if (user.passwordHash !== pwHash) {
          showAuthAlert("Mot de passe incorrect. Veuillez réessayer.", "error");
          el("login-password").focus();
          return;
        }

        setSession(user, remember);
        unlockApp(getSession());
      });
    }

    if (el("register-form")) {
      el("register-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        clearAuthAlert();

        const name = (el("reg-name").value || "").trim();
        const role = el("reg-role") ? el("reg-role").value : "Service à la clientèle";
        const roleKey = resolveRoleKey(role);
        const email = (el("reg-email").value || "").trim().toLowerCase();
        const password = el("reg-password").value || "";
        const confirm = el("reg-confirm").value || "";

        if (name.length < 2) {
          showAuthAlert("Veuillez indiquer votre nom complet (2 caractères minimum).", "error");
          el("reg-name").focus();
          return;
        }
        if (!EMAIL_REGEX.test(email)) {
          showAuthAlert("Veuillez entrer une adresse courriel valide (ex. nom@shopexpress.ca).", "error");
          el("reg-email").focus();
          return;
        }
        if (password.length < 6) {
          showAuthAlert("Le mot de passe doit contenir au moins 6 caractères.", "error");
          el("reg-password").focus();
          return;
        }
        if (password !== confirm) {
          showAuthAlert("Les deux mots de passe ne correspondent pas.", "error");
          el("reg-confirm").focus();
          return;
        }

        const users = loadUsers();
        if (users.some((u) => u.email.toLowerCase() === email)) {
          showAuthAlert("Un compte existe déjà avec cette adresse courriel. Utilisez l'onglet Connexion.", "error");
          return;
        }

        const newUser = {
          name,
          email,
          role: ROLE_CONFIG[roleKey].label,
          roleKey,
          passwordHash: await hashPassword(password),
          createdAt: new Date().toISOString(),
        };
        users.push(newUser);
        saveUsers(users);

        setSession(newUser, true);
        el("register-form").reset();
        updatePasswordStrength("");
        updateRolePreview();
        unlockApp(getSession());
      });
    }

    const profileBtn = el("profile-btn");
    const profilePop = el("profile-popover");
    if (profileBtn && profilePop) {
      profileBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (el("notif-popover")) el("notif-popover").classList.remove("open");
        const isOpen = profilePop.classList.toggle("open");
        profileBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
      });
      profilePop.addEventListener("click", (e) => e.stopPropagation());
      document.addEventListener("click", () => {
        profilePop.classList.remove("open");
        profileBtn.setAttribute("aria-expanded", "false");
      });
    }

    if (el("logout-btn")) {
      el("logout-btn").addEventListener("click", () => {
        lockApp("Vous avez été déconnecté de ShopExpress Radar.");
      });
    }
  });
})();
