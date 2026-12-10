
const THREAD_KEY = 'cloudops_sentinel_thread_id';

function newThreadId() {
  return 'incident-' + crypto.randomUUID();
}

let threadId = localStorage.getItem(THREAD_KEY) || newThreadId();
localStorage.setItem(THREAD_KEY, threadId);

const q = document.getElementById('question');
const send = document.getElementById('sendBtn');
const messages = document.getElementById('messages');
const upload = document.getElementById('uploadBtn');
const fileInput = document.getElementById('fileInput');
const uploadStatus = document.getElementById('uploadStatus');
const fileLabel = document.getElementById('fileLabel');
const starters = document.getElementById('starterPrompts');
const sessionId = document.getElementById('sessionId');
const newSessionBtn = document.getElementById('newSessionBtn');

function renderSession() {
  if (sessionId) {
    sessionId.textContent = 'MEMORY / ' + threadId.slice(-8).toUpperCase();
  }
}

renderSession();

function esc(s = '') {
  return String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;'
  }[c]));
}

function addMessage(role, html, meta = '') {
  const el = document.createElement('div');
  el.className = `message ${role}`;

  const avatar = role === 'assistant'
    ? '<div class="avatar">S</div>'
    : '';

  const label = role === 'assistant'
    ? 'CLOUDOPS SENTINEL'
    : 'ON-CALL ENGINEER';

  el.innerHTML = `
    ${avatar}
    <div class="message-body">
      <div class="message-label">${label}</div>
      <div class="bubble">${html}</div>
      ${meta}
    </div>
  `;

  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;

  return el;
}

function loadingMarkup() {
  return '<span class="thinking">Running Self-RAG <i></i><i></i><i></i></span>';
}

function pretty(v = '') {
  return String(v)
    .replaceAll('_', ' ')
    .replace(/\b\w/g, m => m.toUpperCase());
}

function formatMetric(value, suffix = '') {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return 'N/A';
  }

  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: 2
  }) + suffix;
}

function telemetryMarkup(telemetry) {
  if (!telemetry) return '';

  const cost = telemetry.estimated_cost_usd;

  return `
    <div class="telemetry-card">
      <div class="telemetry-heading">
        <span>PERFORMANCE & OBSERVABILITY</span>
        <span class="telemetry-live">MEASURED</span>
      </div>

      <div class="telemetry-grid">
        <div class="telemetry-item">
          <small>TOTAL LATENCY</small>
          <strong>${esc(formatMetric(telemetry.total_latency_ms, ' ms'))}</strong>
        </div>

        <div class="telemetry-item">
          <small>RETRIEVAL LATENCY</small>
          <strong>${esc(formatMetric(telemetry.retrieval_latency_ms, ' ms'))}</strong>
        </div>

        <div class="telemetry-item">
          <small>LLM LATENCY</small>
          <strong>${esc(formatMetric(telemetry.llm_latency_ms, ' ms'))}</strong>
        </div>

        <div class="telemetry-item">
          <small>PROMPT TOKENS</small>
          <strong>${esc(formatMetric(telemetry.prompt_tokens))}</strong>
        </div>

        <div class="telemetry-item">
          <small>COMPLETION TOKENS</small>
          <strong>${esc(formatMetric(telemetry.completion_tokens))}</strong>
        </div>

        <div class="telemetry-item">
          <small>TOTAL TOKENS</small>
          <strong>${esc(formatMetric(telemetry.total_tokens))}</strong>
        </div>

        <div class="telemetry-item">
          <small>ESTIMATED COST</small>
          <strong>${cost == null ? 'Not configured' : '$' + esc(formatMetric(cost))}</strong>
        </div>
      </div>
    </div>
  `;
}

async function ask() {
  const question = q.value.trim();

  if (!question) return;

  starters.style.display = 'none';
  addMessage('user', esc(question));

  q.value = '';
  send.disabled = true;

  const loading = addMessage('assistant', loadingMarkup());

  try {
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        question,
        thread_id: threadId
      })
    });

    const data = await r.json();

    if (!r.ok) {
      throw new Error(data.detail || 'Request failed');
    }

    loading.remove();

    let meta = `
      <div class="meta-card">
        <div class="verification">
          <span class="tag">ROUTE · ${esc(data.route)}</span>
    `;

    if (data.support_status) {
      meta += `<span class="tag ok">IsSUP · ${esc(pretty(data.support_status))}</span>`;
    }

    if (data.usefulness) {
      meta += `<span class="tag ok">IsUSE · ${esc(pretty(data.usefulness))}</span>`;
    }

    if (data.used_web_search) {
      meta += '<span class="tag web">INTERNET SEARCH USED</span>';
    }

    meta += `
      <span class="tag memory">
        SQLITE MEMORY · ${data.memory_turns || 0}
        TURN${(data.memory_turns || 0) === 1 ? '' : 'S'}
      </span>
      </div>
    `;

    // Performance and cost observability
    meta += telemetryMarkup(data.telemetry);

    // Source citations
    if (data.sources?.length) {
      meta += '<div class="sources">';

      meta += data.sources.map(s => `
        <div class="source">
          <span class="source-icon">
            ${s.type === 'web' ? 'WEB' : 'DOC'}
          </span>
          <span>
            ${esc(s.title || s.source || 'Evidence')}
            ${s.page ? ' · p.' + esc(s.page) : ''}
            ${s.url
              ? ` · <a target="_blank" rel="noopener" href="${esc(s.url)}">open source ↗</a>`
              : ''}
          </span>
        </div>
      `).join('');

      meta += '</div>';
    }

    // Self-RAG workflow trace
    if (data.trace?.length) {
      meta += `
        <div class="trace">
          <details>
            <summary>Inspect Self-RAG workflow trace</summary>
            <ol>
              ${data.trace.map(t => `<li>${esc(t)}</li>`).join('')}
            </ol>
          </details>
        </div>
      `;
    }

    meta += '</div>';

    addMessage('assistant', esc(data.answer), meta);

  } catch (e) {
    loading.remove();
    addMessage('assistant', 'Request failed: ' + esc(e.message));

  } finally {
    send.disabled = false;
    q.focus();
  }
}

// Chat controls
send.addEventListener('click', ask);

q.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    ask();
  }
});

// Starter prompts
starters.addEventListener('click', e => {
  const b = e.target.closest('button[data-q]');

  if (!b) return;

  q.value = b.dataset.q;
  q.focus();
});

// Upload controls
fileInput.addEventListener('change', () => {
  fileLabel.textContent = fileInput.files[0]?.name || 'Choose runbook';
  uploadStatus.textContent = '';
});

upload.addEventListener('click', async () => {
  const file = fileInput.files[0];

  if (!file) {
    uploadStatus.textContent = 'Choose a runbook first.';
    return;
  }

  upload.disabled = true;
  uploadStatus.textContent = 'Indexing private operational knowledge...';

  try {
    const fd = new FormData();
    fd.append('file', file);

    const r = await fetch('/api/upload', {
      method: 'POST',
      body: fd
    });

    const d = await r.json();

    if (!r.ok) {
      throw new Error(d.detail || 'Upload failed');
    }

    uploadStatus.textContent =
      `Success: ${d.chunks_indexed} chunks indexed in ${d.namespace}`;

  } catch (e) {
    uploadStatus.textContent = 'Error: ' + e.message;

  } finally {
    upload.disabled = false;
  }
});

// New incident session
newSessionBtn?.addEventListener('click', () => {
  threadId = newThreadId();

  localStorage.setItem(THREAD_KEY, threadId);
  renderSession();

  messages.innerHTML = `
    <div class="message assistant">
      <div class="avatar">S</div>
      <div class="message-body">
        <div class="message-label">CLOUDOPS SENTINEL</div>
        <div class="bubble intro">
          New incident memory session started. Describe the production issue
          and I'll build context across your follow-up questions.
        </div>
      </div>
    </div>
  `;

  starters.style.display = 'flex';
  q.value = '';
  q.focus();
});



// =========================================
// AUDIT TRAIL & NAVIGATION
// =========================================

const copilotNav = document.getElementById('copilotNav');
const vaultNav = document.getElementById('vaultNav');
const auditNav = document.getElementById('auditNav');

const copilotMetrics = document.getElementById('copilotMetrics');
const copilotConsole = document.getElementById('copilotConsole');
const auditView = document.getElementById('auditView');

const refreshAuditBtn = document.getElementById('refreshAuditBtn');
const auditTableBody = document.getElementById('auditTableBody');
const auditStatus = document.getElementById('auditStatus');

function switchView(view) {
  const isAudit = view === 'audit';

  copilotMetrics.hidden = isAudit;
  copilotMetrics.style.display = isAudit ? 'none' : '';

  copilotConsole.hidden = isAudit;
  copilotConsole.style.display = isAudit ? 'none' : '';

  auditView.hidden = !isAudit;
  auditView.style.display = isAudit ? 'block' : 'none';

  [copilotNav, vaultNav, auditNav].forEach(btn => {
    btn.classList.remove('active');
  });

  if (view === 'audit') {
    auditNav.classList.add('active');
    loadAuditTrail();
  } else if (view === 'vault') {
    vaultNav.classList.add('active');
    document.querySelector('.upload-panel')
      ?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } else {
    copilotNav.classList.add('active');
  }
}

copilotNav.addEventListener('click', () => switchView('copilot'));
vaultNav.addEventListener('click', () => switchView('vault'));
auditNav.addEventListener('click', () => switchView('audit'));

function auditValue(value, suffix = '') {
  if (value === null || value === undefined || value === '') {
    return 'N/A';
  }

  const number = Number(value);

  return Number.isFinite(number)
    ? number.toLocaleString(undefined, { maximumFractionDigits: 2 }) + suffix
    : 'N/A';
}

function renderAuditRecords(records) {
  const successful = records.filter(
    r => (r.request_status || 'success') === 'success'
  );

  const failed = records.filter(
    r => r.request_status === 'failed'
  );

  const rateLimits = records.filter(
    r => r.error_category === 'rate_limit'
  );

  const latencies = records
  .filter(r =>
    r.total_latency_ms !== null &&
    r.total_latency_ms !== undefined &&
    r.total_latency_ms !== ''
  )
  .map(r => Number(r.total_latency_ms))
  .filter(Number.isFinite);

  const averageLatency = latencies.length
    ? latencies.reduce((a, b) => a + b, 0) / latencies.length
    : null;

  document.getElementById('auditTotal').textContent = records.length;
  document.getElementById('auditSuccess').textContent = successful.length;
  document.getElementById('auditFailed').textContent = failed.length;
  document.getElementById('auditLatency').textContent =
    auditValue(averageLatency, ' ms');
  document.getElementById('auditRateLimits').textContent = rateLimits.length;

  if (!records.length) {
    auditTableBody.innerHTML = `
      <tr>
        <td colspan="7" class="audit-empty">
          No audit records found.
        </td>
      </tr>
    `;
    return;
  }

  auditTableBody.innerHTML = records.map(record => {
    const status = record.request_status || 'success';
    const isFailed = status === 'failed';

    const date = record.created_at
      ? new Date(record.created_at).toLocaleString()
      : 'N/A';

    return `
      <tr>
        <td>${esc(date)}</td>
        <td>
          <div class="audit-question" title="${esc(record.question || '')}">
            ${esc(record.question || 'No question recorded')}
          </div>
        </td>
        <td>
          <span class="audit-status ${isFailed ? 'failed' : 'success'}">
            ${esc(pretty(status))}
          </span>
        </td>
        <td>${esc(auditValue(record.http_status))}</td>
        <td>${esc(auditValue(record.total_latency_ms, ' ms'))}</td>
        <td>${esc(auditValue(record.total_tokens))}</td>
        <td>${esc(pretty(record.error_category || 'None'))}</td>
      </tr>
    `;
  }).join('');
}

async function loadAuditTrail() {
  auditStatus.textContent = 'Loading records...';
  refreshAuditBtn.disabled = true;

  try {
    const response = await fetch('/api/audits?limit=50');

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const records = await response.json();

    if (!Array.isArray(records)) {
      throw new Error('Unexpected audit API response');
    }

    renderAuditRecords(records);
    auditStatus.textContent = `Loaded ${records.length} records`;

  } catch (error) {
    auditStatus.textContent = 'Failed to load audit records';

    auditTableBody.innerHTML = `
      <tr>
        <td colspan="7" class="audit-empty">
          ${esc(error.message)}
        </td>
      </tr>
    `;

  } finally {
    refreshAuditBtn.disabled = false;
  }
}

refreshAuditBtn.addEventListener('click', loadAuditTrail);
