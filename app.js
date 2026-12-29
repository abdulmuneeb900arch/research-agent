/* Basic Expense Tracker — No login, saved locally in browser localStorage */
(function () {
  "use strict";

  const STORAGE_KEY = "basic_expense_tracker_v1";

  const EXPENSE_CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Housing & Rent",
    "Utilities & Bills",
    "Transport",
    "Shopping",
    "Health",
    "Entertainment",
    "Education",
    "Travel",
    "Other",
  ];

  const INCOME_CATEGORIES = [
    "Salary",
    "Freelance",
    "Business",
    "Gift",
    "Refund",
    "Other",
  ];

  const CURRENCY_LOCALES = {
    INR: "en-IN",
    USD: "en-US",
    EUR: "de-DE",
    GBP: "en-GB",
  };

  let state = loadState();
  let currentType = "expense";

  function getDefaultTheme() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    const sel = document.getElementById("themeSelect");
    if (sel) sel.value = resolved;
  }

  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return { currency: "INR", theme: getDefaultTheme(), transactions: [] };
      const parsed = JSON.parse(raw);
      return {
        currency: CURRENCY_LOCALES[parsed.currency] ? parsed.currency : "INR",
        theme: parsed.theme === "dark" || parsed.theme === "light" ? parsed.theme : getDefaultTheme(),
        transactions: Array.isArray(parsed.transactions) ? parsed.transactions : [],
      };
    } catch {
      return { currency: "INR", theme: getDefaultTheme(), transactions: [] };
    }
  }

  function saveState() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  }

  function todayIso() {
    const d = new Date();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${d.getFullYear()}-${m}-${day}`;
  }

  function currentMonthStr() {
    return todayIso().slice(0, 7);
  }

  function formatMoney(amount) {
    const locale = CURRENCY_LOCALES[state.currency] || "en-IN";
    const num = Number(amount) || 0;
    const hasCents = Math.abs(num % 1) > 0.001;
    return new Intl.NumberFormat(locale, {
      style: "currency",
      currency: state.currency,
      minimumFractionDigits: hasCents ? 2 : 0,
      maximumFractionDigits: 2,
    }).format(num);
  }

  function formatDate(iso) {
    if (!iso) return "";
    const [y, m, d] = iso.split("-").map(Number);
    if (!y || !m || !d) return iso;
    return new Date(y, m - 1, d).toLocaleDateString(undefined, {
      day: "numeric",
      month: "short",
      year: "numeric",
    });
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function csvCell(val) {
    let s = String(val ?? "");
    if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return `"${s.replace(/"/g, '""')}"`;
  }

  function populateFormCategories(selected) {
    const list = currentType === "income" ? INCOME_CATEGORIES : EXPENSE_CATEGORIES;
    const sel = document.getElementById("txCategory");
    sel.innerHTML = list
      .map((cat) => `<option value="${escapeHtml(cat)}">${escapeHtml(cat)}</option>`)
      .join("");
    if (selected && list.includes(selected)) {
      sel.value = selected;
    }
  }

  function populateFilterCategories() {
    const sel = document.getElementById("categoryFilter");
    const prev = sel.value;
    const all = Array.from(new Set([...EXPENSE_CATEGORIES, ...INCOME_CATEGORIES]));
    sel.innerHTML =
      '<option value="all">All Categories</option>' +
      all.map((cat) => `<option value="${escapeHtml(cat)}">${escapeHtml(cat)}</option>`).join("");
    sel.value = all.includes(prev) ? prev : "all";
  }

  function setType(type, selectedCategory) {
    currentType = type === "income" ? "income" : "expense";
    document.querySelectorAll(".toggle-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.type === currentType);
    });
    populateFormCategories(selectedCategory);
  }

  function resetForm() {
    document.getElementById("txId").value = "";
    document.getElementById("txTitle").value = "";
    document.getElementById("txAmount").value = "";
    document.getElementById("txDate").value = todayIso();
    document.getElementById("formHeading").textContent = "Add Transaction";
    document.getElementById("submitBtn").textContent = "Add Transaction";
    document.getElementById("cancelEditBtn").classList.add("hidden");
    setType("expense");
  }

  function getFilteredTransactions() {
    const month = document.getElementById("monthFilter").value;
    const query = document.getElementById("searchInput").value.trim().toLowerCase();
    const type = document.getElementById("typeFilter").value;
    const category = document.getElementById("categoryFilter").value;

    return state.transactions
      .filter((t) => {
        if (month && !t.date.startsWith(month)) return false;
        if (type !== "all" && t.type !== type) return false;
        if (category !== "all" && t.category !== category) return false;
        if (query) {
          return (
            t.title.toLowerCase().includes(query) ||
            t.category.toLowerCase().includes(query)
          );
        }
        return true;
      })
      .sort((a, b) => b.date.localeCompare(a.date) || b.id.localeCompare(a.id));
  }

  function renderSummaryAndBreakdown() {
    const month = document.getElementById("monthFilter").value;
    const scoped = month
      ? state.transactions.filter((t) => t.date.startsWith(month))
      : state.transactions;

    const income = scoped
      .filter((t) => t.type === "income")
      .reduce((sum, t) => sum + t.amount, 0);
    const expenses = scoped
      .filter((t) => t.type === "expense")
      .reduce((sum, t) => sum + t.amount, 0);
    const balance = income - expenses;

    const balEl = document.getElementById("balanceAmount");
    balEl.textContent = formatMoney(balance);
    balEl.className = "value " + (balance > 0 ? "income" : balance < 0 ? "expense" : "");
    document.getElementById("incomeAmount").textContent = formatMoney(income);
    document.getElementById("expenseAmount").textContent = formatMoney(expenses);

    // Category Breakdown (expenses)
    const breakdownEl = document.getElementById("categoryBreakdown");
    document.getElementById("breakdownTotal").textContent = formatMoney(expenses);

    const totals = new Map();
    scoped
      .filter((t) => t.type === "expense")
      .forEach((t) => totals.set(t.category, (totals.get(t.category) || 0) + t.amount));

    const sorted = Array.from(totals.entries()).sort((a, b) => b[1] - a[1]);
    if (sorted.length === 0) {
      breakdownEl.innerHTML = '<p class="muted small">No expenses recorded for this period.</p>';
      return;
    }

    breakdownEl.innerHTML = sorted
      .map(([cat, amount]) => {
        const pct = expenses > 0 ? Math.round((amount / expenses) * 100) : 0;
        return `
          <div class="breakdown-row">
            <div class="breakdown-top">
              <span>${escapeHtml(cat)}</span>
              <span><strong>${escapeHtml(formatMoney(amount))}</strong> <span class="muted">(${pct}%)</span></span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width: ${pct}%"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderTable() {
    const list = getFilteredTransactions();
    const tbody = document.getElementById("txTableBody");
    const empty = document.getElementById("emptyMessage");

    document.getElementById("txCount").textContent =
      `${list.length} ${list.length === 1 ? "item" : "items"}`;

    if (list.length === 0) {
      tbody.innerHTML = "";
      empty.classList.remove("hidden");
      return;
    }

    empty.classList.add("hidden");
    tbody.innerHTML = list
      .map((t) => {
        const sign = t.type === "income" ? "+" : "−";
        return `
          <tr>
            <td style="white-space:nowrap">${escapeHtml(formatDate(t.date))}</td>
            <td><strong>${escapeHtml(t.title)}</strong></td>
            <td><span class="cat-badge">${escapeHtml(t.category)}</span></td>
            <td class="num ${t.type === "income" ? "income" : "expense"}"><strong>${sign}${escapeHtml(formatMoney(t.amount))}</strong></td>
            <td class="actions">
              <button class="link-btn" type="button" data-edit="${escapeHtml(t.id)}">Edit</button>
              <button class="link-btn delete" type="button" data-delete="${escapeHtml(t.id)}">Delete</button>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-edit]").forEach((btn) => {
      btn.onclick = () => startEdit(btn.dataset.edit);
    });
    tbody.querySelectorAll("[data-delete]").forEach((btn) => {
      btn.onclick = () => deleteTransaction(btn.dataset.delete);
    });
  }

  function render() {
    renderSummaryAndBreakdown();
    renderTable();
  }

  function startEdit(id) {
    const tx = state.transactions.find((t) => t.id === id);
    if (!tx) return;
    document.getElementById("txId").value = tx.id;
    document.getElementById("txTitle").value = tx.title;
    document.getElementById("txAmount").value = tx.amount;
    document.getElementById("txDate").value = tx.date;
    setType(tx.type, tx.category);
    document.getElementById("formHeading").textContent = "Edit Transaction";
    document.getElementById("submitBtn").textContent = "Save Changes";
    document.getElementById("cancelEditBtn").classList.remove("hidden");
    document.getElementById("txTitle").focus();
  }

  function deleteTransaction(id) {
    if (!confirm("Delete this transaction?")) return;
    state.transactions = state.transactions.filter((t) => t.id !== id);
    if (document.getElementById("txId").value === id) resetForm();
    saveState();
    render();
  }

  function exportCsv() {
    const list = getFilteredTransactions();
    if (list.length === 0) {
      alert("No transactions to export.");
      return;
    }
    const header = ["Date", "Type", "Description", "Category", "Amount"];
    const lines = [header.map(csvCell).join(",")];
    list.forEach((t) => {
      lines.push(
        [t.date, t.type, t.title, t.category, t.amount.toFixed(2)].map(csvCell).join(",")
      );
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `expenses-${todayIso()}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function bindEvents() {
    document.querySelectorAll(".toggle-btn").forEach((btn) => {
      btn.onclick = () => setType(btn.dataset.type);
    });

    document.getElementById("txForm").onsubmit = (e) => {
      e.preventDefault();
      const id = document.getElementById("txId").value;
      const title = document.getElementById("txTitle").value.trim();
      const amount = Number(document.getElementById("txAmount").value);
      const date = document.getElementById("txDate").value;
      const category = document.getElementById("txCategory").value;

      if (!title || !(amount > 0) || !date) return;

      if (id) {
        const idx = state.transactions.findIndex((t) => t.id === id);
        if (idx >= 0) {
          state.transactions[idx] = { id, type: currentType, title, amount, date, category };
        }
      } else {
        state.transactions.push({
          id: `tx_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          type: currentType,
          title,
          amount,
          date,
          category,
        });
      }

      saveState();
      resetForm();
      render();
    };

    document.getElementById("cancelEditBtn").onclick = resetForm;

    document.getElementById("themeSelect").onchange = (e) => {
      state.theme = e.target.value === "dark" ? "dark" : "light";
      saveState();
      applyTheme(state.theme);
    };

    document.getElementById("currencySelect").onchange = (e) => {
      state.currency = e.target.value;
      saveState();
      render();
    };

    document.getElementById("monthFilter").onchange = render;
    document.getElementById("clearMonthBtn").onclick = () => {
      document.getElementById("monthFilter").value = "";
      render();
    };

    document.getElementById("searchInput").oninput = renderTable;
    document.getElementById("typeFilter").onchange = renderTable;
    document.getElementById("categoryFilter").onchange = renderTable;

    document.getElementById("exportCsvBtn").onclick = exportCsv;
    document.getElementById("clearAllBtn").onclick = () => {
      if (state.transactions.length === 0) return;
      if (!confirm("Delete ALL transactions? This cannot be undone.")) return;
      state.transactions = [];
      saveState();
      resetForm();
      render();
    };
  }

  // Init
  applyTheme(state.theme);
  document.getElementById("currencySelect").value = state.currency;
  document.getElementById("monthFilter").value = currentMonthStr();
  populateFilterCategories();
  resetForm();
  bindEvents();
  render();
})();
