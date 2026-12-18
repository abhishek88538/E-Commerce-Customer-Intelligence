document.addEventListener('DOMContentLoaded', () => {
    const modeTabs = document.querySelectorAll('.mode-tab');
    const tabPanels = document.querySelectorAll('.tab-panel');
    const historyTbody = document.getElementById('history-tbody');
    const clearHistoryBtn = document.getElementById('clear-history-btn');

    let historyLog = [];

    // ── Mode Tab Switching ─────────────────────────────────────────────────────
    modeTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const targetId = tab.getAttribute('data-tab');
            modeTabs.forEach(t => t.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));
            tab.classList.add('active');
            document.getElementById(targetId).classList.add('active');
        });
    });

    // ── Load Initial Model Stats ───────────────────────────────────────────────
    async function loadStats() {
        try {
            const res = await fetch('/api/stats');
            if (!res.ok) return;
            const stats = await res.json();

            const count = (stats.models_loaded || []).length;
            document.getElementById('model-badge-text').innerHTML =
                `Models Active: <strong>${count}/3 Ready</strong>`;
            document.getElementById('kpi-churn-auc').textContent =
                `ROC-AUC ${Number(stats.churn_roc_auc || 0).toFixed(2)}`;
            document.getElementById('kpi-purchase-auc').textContent =
                `PR-AUC ${Number(stats.purchase_pr_auc || 0).toFixed(2)}`;
            document.getElementById('kpi-rec-users').textContent =
                Number(stats.recommender_users || 0).toLocaleString();
            document.getElementById('kpi-rec-products').textContent =
                Number(stats.recommender_products || 0).toLocaleString();
        } catch (err) {
            console.error('Failed to load stats:', err);
        }
    }

    loadStats();

    // ── Churn Predictor ────────────────────────────────────────────────────────
    const predictChurnBtn = document.getElementById('predict-churn-btn');
    const churnPresets = document.querySelectorAll('.churn-preset');

    function getChurnPayload() {
        return {
            customer_id: Number(document.getElementById('churn-customer-id').value || 17850),
            recency: Number(document.getElementById('churn-recency').value || 0),
            frequency: Number(document.getElementById('churn-frequency').value || 1),
            monetary: Number(document.getElementById('churn-monetary').value || 0),
            avg_order_value: Number(document.getElementById('churn-aov').value || 0),
            customer_lifetime_days: Number(document.getElementById('churn-lifetime').value || 1),
            purchase_rate: Number(document.getElementById('churn-rate').value || 0),
        };
    }

    churnPresets.forEach(chip => {
        chip.addEventListener('click', () => {
            document.getElementById('churn-customer-id').value = chip.dataset.id;
            document.getElementById('churn-recency').value = chip.dataset.recency;
            document.getElementById('churn-frequency').value = chip.dataset.frequency;
            document.getElementById('churn-monetary').value = chip.dataset.monetary;
            document.getElementById('churn-aov').value = chip.dataset.aov;
            document.getElementById('churn-lifetime').value = chip.dataset.lifetime;
            document.getElementById('churn-rate').value = chip.dataset.rate;
            runChurnPrediction();
        });
    });

    predictChurnBtn.addEventListener('click', runChurnPrediction);

    async function runChurnPrediction() {
        const btnText = predictChurnBtn.querySelector('.btn-text-content');
        predictChurnBtn.disabled = true;
        btnText.textContent = 'Predicting...';
        const payload = getChurnPayload();

        try {
            const res = await fetch('/predict/churn', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (!res.ok || data.error) {
                alert(data.error || 'Churn prediction failed.');
                return;
            }
            renderChurnResult(data);
            addHistory(
                'Churn',
                `Customer #${data.customer_id} (R:${payload.recency}d, F:${payload.frequency}, £${payload.monetary})`,
                `${data.churn_risk_label} RISK`,
                `${data.churn_percentage}%`,
                data.meta.color
            );
        } catch (err) {
            console.error(err);
            alert('Unable to reach server.');
        } finally {
            predictChurnBtn.disabled = false;
            btnText.textContent = 'Predict Churn Risk';
        }
    }

    function renderChurnResult(data) {
        document.getElementById('churn-placeholder').classList.add('hidden');
        document.getElementById('churn-active-result').classList.remove('hidden');

        const meta = data.meta || {};
        const color = meta.color || '#8b5cf6';

        const badge = document.getElementById('churn-emoji-badge');
        badge.textContent = meta.emoji || '⚠️';
        badge.style.borderColor = color;
        badge.style.boxShadow = `0 0 25px ${color}40`;

        const tag = document.getElementById('churn-risk-tag');
        tag.textContent = `${data.churn_risk_label} RISK`;
        tag.style.backgroundColor = `${color}25`;
        tag.style.color = color;

        const heading = document.getElementById('churn-label-heading');
        heading.textContent = `${data.churn_percentage}% Churn Probability`;
        heading.style.color = color;

        document.getElementById('churn-desc').textContent = meta.description || '';
        document.getElementById('churn-prob-val').textContent = `${data.churn_percentage}%`;
        document.getElementById('churn-recommendation').textContent = data.recommendation || '';

        const bar = document.getElementById('churn-prob-bar');
        bar.style.width = '0%';
        bar.style.backgroundColor = color;
        requestAnimationFrame(() => {
            bar.style.width = `${Math.min(100, Math.max(0, data.churn_percentage))}%`;
        });

        renderFactorList('churn-shap-list', data.top_factors || [], 'increases_churn');
    }

    // ── Purchase Predictor ─────────────────────────────────────────────────────
    const predictPurchaseBtn = document.getElementById('predict-purchase-btn');
    const purchasePresets = document.querySelectorAll('.purchase-preset');

    function getPurchasePayload() {
        return {
            customer_id: Number(document.getElementById('purch-customer-id').value || 17850),
            recency: Number(document.getElementById('purch-recency').value || 0),
            frequency: Number(document.getElementById('purch-frequency').value || 1),
            monetary: Number(document.getElementById('purch-monetary').value || 0),
            avg_order_value: Number(document.getElementById('purch-aov').value || 0),
            customer_lifetime_days: Number(document.getElementById('purch-lifetime').value || 1),
            purchase_rate: Number(document.getElementById('purch-rate').value || 0),
        };
    }

    purchasePresets.forEach(chip => {
        chip.addEventListener('click', () => {
            document.getElementById('purch-customer-id').value = chip.dataset.id;
            document.getElementById('purch-recency').value = chip.dataset.recency;
            document.getElementById('purch-frequency').value = chip.dataset.frequency;
            document.getElementById('purch-monetary').value = chip.dataset.monetary;
            document.getElementById('purch-aov').value = chip.dataset.aov;
            document.getElementById('purch-lifetime').value = chip.dataset.lifetime;
            document.getElementById('purch-rate').value = chip.dataset.rate;
            runPurchasePrediction();
        });
    });

    predictPurchaseBtn.addEventListener('click', runPurchasePrediction);

    async function runPurchasePrediction() {
        const btnText = predictPurchaseBtn.querySelector('.btn-text-content');
        predictPurchaseBtn.disabled = true;
        btnText.textContent = 'Scoring...';
        const payload = getPurchasePayload();

        try {
            const res = await fetch('/predict/purchase', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (!res.ok || data.error) {
                alert(data.error || 'Purchase prediction failed.');
                return;
            }
            renderPurchaseResult(data);
            addHistory(
                'Purchase',
                `Customer #${data.customer_id} (R:${payload.recency}d, F:${payload.frequency}, £${payload.monetary})`,
                data.predicted_label,
                `${data.purchase_percentage}%`,
                data.meta.color
            );
        } catch (err) {
            console.error(err);
            alert('Unable to reach server.');
        } finally {
            predictPurchaseBtn.disabled = false;
            btnText.textContent = 'Predict Purchase Intent';
        }
    }

    function renderPurchaseResult(data) {
        document.getElementById('purch-placeholder').classList.add('hidden');
        document.getElementById('purch-active-result').classList.remove('hidden');

        const meta = data.meta || {};
        const color = meta.color || '#10b981';

        const badge = document.getElementById('purch-emoji-badge');
        badge.textContent = meta.emoji || '🛍️';
        badge.style.borderColor = color;
        badge.style.boxShadow = `0 0 25px ${color}40`;

        const tag = document.getElementById('purch-tier-tag');
        tag.textContent = meta.label || 'Intent Score';
        tag.style.backgroundColor = `${color}25`;
        tag.style.color = color;

        const heading = document.getElementById('purch-label-heading');
        heading.textContent = data.predicted_label;
        heading.style.color = color;

        document.getElementById('purch-desc').textContent = meta.description || '';
        document.getElementById('purch-prob-val').textContent = `${data.purchase_percentage}%`;
        document.getElementById('purch-action').textContent = data.suggested_action || '';

        const bar = document.getElementById('purch-prob-bar');
        bar.style.width = '0%';
        bar.style.backgroundColor = color;
        requestAnimationFrame(() => {
            bar.style.width = `${Math.min(100, Math.max(0, data.purchase_percentage))}%`;
        });

        renderFactorList('purch-shap-list', data.top_factors || [], 'increases_purchase');
    }

    // ── Shared Feature Breakdown Renderer ──────────────────────────────────────
    function renderFactorList(containerId, factors, positiveImpactKey) {
        const container = document.getElementById(containerId);
        container.innerHTML = '';
        if (!factors.length) {
            container.innerHTML = '<div class="breakdown-placeholder">Feature importance unavailable for this model.</div>';
            return;
        }
        const maxVal = Math.max(...factors.map(f => Math.abs(f.shap_value)), 0.0001);

        factors.forEach(factor => {
            const pct = Math.min(100, (Math.abs(factor.shap_value) / maxVal) * 100);
            const isPositive = factor.impact === positiveImpactKey;
            const color = isPositive ? '#f59e0b' : '#10b981';

            const item = document.createElement('div');
            item.className = 'breakdown-item';
            item.innerHTML = `
                <div class="breakdown-meta">
                    <span class="breakdown-name">${factor.feature} = ${factor.value}</span>
                    <span class="breakdown-score">${factor.shap_value >= 0 ? '+' : ''}${factor.shap_value}</span>
                </div>
                <div class="breakdown-track">
                    <div class="breakdown-fill" style="width: ${pct}%; background-color: ${color};"></div>
                </div>
            `;
            container.appendChild(item);
        });
    }

    // ── Product Recommendations ────────────────────────────────────────────────
    const recBtn = document.getElementById('recommend-btn');
    const recTopN = document.getElementById('rec-top-n');
    const recTopNVal = document.getElementById('rec-top-n-val');
    const recPresets = document.querySelectorAll('.rec-preset');

    recTopN.addEventListener('input', () => {
        recTopNVal.textContent = `${recTopN.value} items`;
    });

    recPresets.forEach(chip => {
        chip.addEventListener('click', () => {
            document.getElementById('rec-customer-id').value = chip.dataset.id;
            runRecommendations();
        });
    });

    recBtn.addEventListener('click', runRecommendations);

    async function runRecommendations() {
        const cid = Number(document.getElementById('rec-customer-id').value || 1005);
        const topN = Number(recTopN.value || 8);
        const btnText = recBtn.querySelector('.btn-text-content');
        recBtn.disabled = true;
        btnText.textContent = 'Generating...';

        try {
            const res = await fetch(`/recommend/${cid}?top_n=${topN}`);
            const data = await res.json();
            if (!res.ok || data.error) {
                alert(data.error || 'Failed to generate recommendations.');
                return;
            }
            renderRecommendations(data);
            const topItem = (data.recommendations || [])[0];
            addHistory(
                'Recommender',
                `Customer #${data.customer_id} (Top ${data.total})`,
                topItem ? `#${topItem.product_id} (${topItem.category})` : 'No items',
                topItem ? `${topItem.match_pct}% match` : '--',
                '#8b5cf6'
            );
        } catch (err) {
            console.error(err);
            alert('Unable to reach server.');
        } finally {
            recBtn.disabled = false;
            btnText.textContent = 'Generate Recommendations';
        }
    }

    function renderRecommendations(data) {
        document.getElementById('rec-result-title').textContent =
            `Top ${data.total} Picks for Customer #${data.customer_id}`;
        const list = document.getElementById('rec-list');
        list.innerHTML = '';

        (data.recommendations || []).forEach(rec => {
            const row = document.createElement('div');
            row.className = 'rec-item';
            row.innerHTML = `
                <div class="rec-left">
                    <div class="rec-rank">#${rec.rank}</div>
                    <div>
                        <div class="rec-title">Product #${rec.product_id} &bull; ${rec.brand}</div>
                        <div class="rec-sub">${rec.category} &bull; Match ${rec.match_pct}%</div>
                    </div>
                </div>
                <div class="rec-right">
                    <div class="rec-price">£${rec.price.toFixed(2)}</div>
                    <div class="rec-score">Score ${rec.predicted_score.toFixed(2)} / 5</div>
                </div>
            `;
            list.appendChild(row);
        });
    }

    // ── Session History Log ────────────────────────────────────────────────────
    function addHistory(moduleName, summary, resultText, metricText, color) {
        const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        historyLog.unshift({ moduleName, summary, resultText, metricText, color, now });
        if (historyLog.length > 20) historyLog.pop();
        renderHistory();
    }

    function renderHistory() {
        historyTbody.innerHTML = '';
        if (!historyLog.length) {
            historyTbody.innerHTML =
                '<tr class="empty-row"><td colspan="5">No predictions yet. Run a churn check, purchase forecast, or product recommendation above!</td></tr>';
            return;
        }
        historyLog.forEach(entry => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><span class="pill" style="background:${entry.color}25;color:${entry.color};">${entry.moduleName}</span></td>
                <td>${entry.summary}</td>
                <td><strong>${entry.resultText}</strong></td>
                <td>${entry.metricText}</td>
                <td>${entry.now}</td>
            `;
            historyTbody.appendChild(tr);
        });
    }

    clearHistoryBtn.addEventListener('click', () => {
        historyLog = [];
        renderHistory();
    });
});

