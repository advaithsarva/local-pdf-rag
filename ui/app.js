/* local-pdf-rag — ZERO UI client controller (100% XSS-safe DOM rendering) */
(function () {
  'use strict';

  let lastJsonPayload = null;

  function escapeHtml(val) {
    return String(val == null ? '' : val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function initTheme() {
    const html = document.documentElement;
    const saved = localStorage.getItem('zero-theme') || 'light';
    html.setAttribute('data-theme', saved);

    const btn = document.getElementById('themeToggle');
    if (btn) {
      btn.addEventListener('click', () => {
        const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        html.setAttribute('data-theme', next);
        try { localStorage.setItem('zero-theme', next); } catch (e) {}
      });
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch('/api/status');
      const data = await res.json();
      if (data.error) throw new Error(data.error);

      document.getElementById('statChunks').textContent = (data.chunks || 0).toLocaleString();
      document.getElementById('statDim').textContent = `${data.embedding_dim || 768}-dim float32 · ${data.pdf_present ? 'PDF on disk' : 'index only'}`;
      document.getElementById('statPages').textContent = `${data.page_min}–${data.page_max}`;
      document.getElementById('statMinScore').textContent = String(data.min_score ?? 0.35);
      document.getElementById('navCorpusStatus').textContent = `${(data.chunks || 0).toLocaleString()} CHUNKS · CPU`;

      const sel = document.getElementById('retrieverSelect');
      if (sel && Array.isArray(data.retrievers) && data.retrievers.length) {
        sel.innerHTML = '';
        data.retrievers.forEach(r => {
          const opt = document.createElement('option');
          opt.value = r.id;
          opt.textContent = r.label;
          sel.appendChild(opt);
        });
      }
    } catch (err) {
      document.getElementById('statMode').textContent = `Status error: ${err.message}`;
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch('/api/samples');
      const data = await res.json();

      const inEl = document.getElementById('sampleInCorpus');
      const outEl = document.getElementById('sampleOutCorpus');
      inEl.innerHTML = '';
      outEl.innerHTML = '';

      (data.in_corpus || []).slice(0, 5).forEach(item => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'sample-chip';
        b.textContent = item.query;
        b.addEventListener('click', () => {
          document.getElementById('queryInput').value = item.query;
          runQuery();
        });
        inEl.appendChild(b);
      });

      (data.out_of_corpus || []).slice(0, 3).forEach(q => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'sample-chip';
        b.textContent = q;
        b.addEventListener('click', () => {
          document.getElementById('queryInput').value = q;
          runQuery();
        });
        outEl.appendChild(b);
      });
    } catch (e) {
      // Optional sample probes
    }
  }

  function renderBadges(data) {
    const badgesEl = document.getElementById('answerBadges');
    badgesEl.innerHTML = '';

    const statusTag = document.createElement('span');
    if (data.abstained) {
      statusTag.className = 'tag amb';
      statusTag.textContent = 'ABSTAINED';
    } else if (data.generated) {
      statusTag.className = 'tag vio';
      statusTag.textContent = `GENERATED · GROUNDING ${data.grounding ?? '—'}`;
    } else {
      statusTag.className = 'tag ok';
      statusTag.textContent = 'EXTRACTIVE · GROUNDING 1.000';
    }
    badgesEl.appendChild(statusTag);

    const msTag = document.createElement('span');
    msTag.className = 'tag acc';
    msTag.textContent = `${data.retrieval_ms ?? 0} MS`;
    badgesEl.appendChild(msTag);
  }

  function renderCitations(pages) {
    const bar = document.getElementById('citationBar');
    bar.innerHTML = '';
    const lbl = document.createElement('span');
    lbl.className = 'mono mute';
    lbl.textContent = 'CITED PAGES:';
    bar.appendChild(lbl);

    if (!pages || !pages.length) {
      const none = document.createElement('span');
      none.className = 'tag mute';
      none.textContent = 'NONE (ABSTAINED)';
      bar.appendChild(none);
      return;
    }

    pages.forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'page-badge';
      btn.textContent = `PAGE ${p}`;
      btn.title = `Scroll to passage #${idx + 1} (page ${p})`;
      btn.addEventListener('click', () => {
        const target = document.getElementById(`passage-rank-${idx + 1}`);
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
      bar.appendChild(btn);
    });
  }

  async function verifyPassageSlice(chunkIndex, outputEl, btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = 'VERIFYING...';
    try {
      const res = await fetch(`/api/chunk?idx=${encodeURIComponent(chunkIndex)}&verify=1`);
      const data = await res.json();
      outputEl.style.display = 'block';
      outputEl.className = data.verified === true ? 'verify-banner' : 'verify-banner warn';
      outputEl.textContent = data.verify_note || data.error || 'Verification complete';
    } catch (err) {
      outputEl.style.display = 'block';
      outputEl.className = 'verify-banner warn';
      outputEl.textContent = `Verification failed: ${err.message}`;
    } finally {
      btnEl.disabled = false;
      btnEl.textContent = 'VERIFY PDF SLICE';
    }
  }

  function renderPassages(passages) {
    const list = document.getElementById('passagesList');
    const meta = document.getElementById('passagesMeta');
    list.innerHTML = '';

    if (!passages || !passages.length) {
      meta.textContent = '0 PASSAGES RETURNED';
      const empty = document.createElement('div');
      empty.className = 'passage-card mono mute';
      empty.textContent = 'No passages retrieved.';
      list.appendChild(empty);
      return;
    }

    meta.textContent = `${passages.length} VERBATIM CHUNKS RETRIEVED`;

    passages.forEach(p => {
      const card = document.createElement('article');
      card.className = 'passage-card';
      card.id = `passage-rank-${p.rank}`;

      const head = document.createElement('div');
      head.className = 'passage-head';

      const rankTag = document.createElement('span');
      rankTag.className = 'tag mute';
      rankTag.textContent = `#${p.rank}`;
      head.appendChild(rankTag);

      const pageTag = document.createElement('span');
      pageTag.className = 'page-badge';
      pageTag.textContent = `PAGE ${p.page}`;
      head.appendChild(pageTag);

      const scoreTag = document.createElement('span');
      scoreTag.className = 'tag ok';
      scoreTag.textContent = `SCORE ${p.score}`;
      head.appendChild(scoreTag);

      const sliceMeta = document.createElement('span');
      sliceMeta.className = 'mono mute';
      sliceMeta.textContent = `CHUNK #${p.chunk_index} · CHARS [${p.start}:${p.end}]`;
      head.appendChild(sliceMeta);

      const verifyBtn = document.createElement('button');
      verifyBtn.type = 'button';
      verifyBtn.className = 'btn ghost sm';
      verifyBtn.style.marginLeft = 'auto';
      verifyBtn.textContent = 'VERIFY PDF SLICE';
      head.appendChild(verifyBtn);

      const body = document.createElement('div');
      body.className = 'passage-text';
      body.textContent = p.text;

      const verifyOut = document.createElement('div');
      verifyOut.className = 'verify-banner';
      verifyOut.style.display = 'none';

      verifyBtn.addEventListener('click', () => verifyPassageSlice(p.chunk_index, verifyOut, verifyBtn));

      card.appendChild(head);
      card.appendChild(body);
      card.appendChild(verifyOut);
      list.appendChild(card);
    });
  }

  async function runQuery() {
    const query = document.getElementById('queryInput').value.trim();
    if (!query) return;

    const retriever = document.getElementById('retrieverSelect').value;
    const k = parseInt(document.getElementById('kInput').value, 10) || 5;
    const generate = document.getElementById('generateCheck').checked;
    const askBtn = document.getElementById('askBtn');
    const answerBody = document.getElementById('answerBody');

    askBtn.disabled = true;
    askBtn.textContent = retriever === 'bm25' ? 'RETRIEVING...' : 'ENCODING ON CPU...';
    answerBody.textContent = `Running ${retriever} retrieval on CPU...`;

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, retriever, k, generate })
      });
      const data = await res.json();
      if (!res.ok || data.error) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }

      answerBody.textContent = data.answer || '';
      document.getElementById('answerReason').textContent = data.reason || '—';
      document.getElementById('statLatency').textContent = `${data.retrieval_ms} ms`;
      document.getElementById('statMode').textContent = `${data.retriever} · ${data.abstained ? 'abstained' : (data.generated ? 'generated' : 'extractive')}`;

      renderBadges(data);
      renderCitations(data.pages);
      renderPassages(data.passages);

      const contractView = {
        answer: data.answer,
        pages: data.pages,
        scores: data.scores,
        generated: data.generated,
        abstained: data.abstained,
        reason: data.reason,
        query: data.query,
        retrieval_ms: data.retrieval_ms
      };
      if (data.grounding !== undefined) contractView.grounding = data.grounding;
      lastJsonPayload = JSON.stringify(contractView, null, 2);
      document.getElementById('jsonTerminal').textContent = lastJsonPayload;
    } catch (err) {
      answerBody.textContent = `Error: ${err.message}`;
      document.getElementById('answerReason').textContent = err.message;
      const badgesEl = document.getElementById('answerBadges');
      badgesEl.innerHTML = '';
      const errTag = document.createElement('span');
      errTag.className = 'tag bad';
      errTag.textContent = 'ERROR';
      badgesEl.appendChild(errTag);
    } finally {
      askBtn.disabled = false;
      askBtn.textContent = 'RUN RETRIEVAL →';
    }
  }

  async function runVerifyInvariant() {
    const btn = document.getElementById('verifyNavBtn');
    const box = document.getElementById('verifySummary');
    btn.disabled = true;
    btn.textContent = 'CHECKING PDF...';
    try {
      const res = await fetch('/api/verify');
      const data = await res.json();
      box.style.display = 'block';
      box.className = data.ok === true ? 'verify-banner' : 'verify-banner warn';
      box.textContent = `${data.note || data.error}${data.elapsed_ms ? ` (${data.elapsed_ms} ms)` : ''}`;
    } catch (err) {
      box.style.display = 'block';
      box.className = 'verify-banner warn';
      box.textContent = `Invariant check failed: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = 'VERIFY INVARIANT';
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    initTheme();
    loadStatus();
    loadSamples();

    document.getElementById('queryForm').addEventListener('submit', (e) => {
      e.preventDefault();
      runQuery();
    });

    document.getElementById('clearBtn').addEventListener('click', () => {
      document.getElementById('queryInput').value = '';
      document.getElementById('answerBody').textContent = 'Cleared. Submit a question or select a SAMPLE query.';
      document.getElementById('answerReason').textContent = 'Awaiting query';
      document.getElementById('jsonTerminal').textContent = '// Run a query to inspect the raw JSON contract returned by ragpdf.answer';
      renderCitations([]);
      renderPassages([]);
      lastJsonPayload = null;
    });

    document.getElementById('verifyNavBtn').addEventListener('click', runVerifyInvariant);

    document.getElementById('copyJsonBtn').addEventListener('click', () => {
      if (!lastJsonPayload) return;
      navigator.clipboard.writeText(lastJsonPayload).then(() => {
        const b = document.getElementById('copyJsonBtn');
        const orig = b.textContent;
        b.textContent = 'COPIED';
        setTimeout(() => { b.textContent = orig; }, 1500);
      });
    });
  });

  // Expose escapeHtml for unit verification if needed
  window.__zeroEscapeHtml = escapeHtml;
})();
