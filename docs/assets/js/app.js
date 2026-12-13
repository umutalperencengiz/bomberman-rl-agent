/* ============================================================
   BombeRLe — page controller
   Renders the report card, wires the agent tournament, the
   recorded round, the source viewer and the sound.
   There is no human-play mode: visitors choose an agent and
   the tournament runs the real policies.
   ============================================================ */

(function () {
  "use strict";

  document.documentElement.classList.add("js");

  var stats = window.BOMB_STATS || null;
  var sourceBundle = window.BOMB_SOURCE || null;
  var replayData = window.BOMB_REPLAY || null;
  var boards = window.BOMB_BOARDS || null;
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function $(selector, scope) {
    return (scope || document).querySelector(selector);
  }

  function $$(selector, scope) {
    return Array.prototype.slice.call(
      (scope || document).querySelectorAll(selector)
    );
  }

  function esc(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pad(value, length) {
    var text = String(value);
    while (text.length < length) text = "0" + text;
    return text;
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  /* ----------------------------------------------------------
     Header, menu and reveal
     ---------------------------------------------------------- */

  var head = $(".site-head");
  var menuToggle = $("[data-menu-toggle]");
  var mobileNav = $("[data-mobile-nav]");

  function updateHead() {
    if (head) head.classList.toggle("is-scrolled", window.scrollY > 8);
  }
  updateHead();
  window.addEventListener("scroll", updateHead, { passive: true });

  function closeMenu() {
    if (!menuToggle || !mobileNav) return;
    menuToggle.setAttribute("aria-expanded", "false");
    mobileNav.classList.remove("is-open");
    mobileNav.hidden = true;
  }

  if (menuToggle && mobileNav) {
    menuToggle.addEventListener("click", function () {
      var open = menuToggle.getAttribute("aria-expanded") === "true";
      if (open) {
        closeMenu();
      } else {
        menuToggle.setAttribute("aria-expanded", "true");
        mobileNav.hidden = false;
        mobileNav.classList.add("is-open");
      }
    });
    $$("a", mobileNav).forEach(function (link) {
      link.addEventListener("click", closeMenu);
    });
    window.addEventListener("keydown", function (event) {
      if (event.key === "Escape") closeMenu();
    });
  }

  function initReveal() {
    var items = $$("[data-reveal]");
    if (!items.length) return;
    if (reducedMotion || !("IntersectionObserver" in window)) {
      items.forEach(function (item) {
        item.classList.add("is-in");
      });
      return;
    }
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-in");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -6% 0px" }
    );
    items.forEach(function (item) {
      observer.observe(item);
    });
  }

  /* ----------------------------------------------------------
     Final report card
     ---------------------------------------------------------- */

  function renderRoster() {
    var host = $("[data-roster]");
    if (!host) return;

    if (!stats || !stats.scorecard || !stats.scorecard.length) {
      host.innerHTML =
        '<p class="chart-empty">The scorecard data could not be loaded.</p>';
      return;
    }

    var sorted = stats.scorecard.slice().sort(function (a, b) {
      return b.score - a.score;
    });

    host.innerHTML = sorted
      .map(function (agent, index) {
        var cardClass = "agent-card";
        if (agent.key === "hope") cardClass += " is-candidate";
        if (agent.key === "rule") cardClass += " is-baseline";
        var scoreWidth = clamp((agent.score / 5.5) * 100, 0, 100);
        var coinWidth = clamp((agent.coins / 3.5) * 100, 0, 100);
        var killWidth = clamp((agent.kills / 0.6) * 100, 0, 100);
        var suicideWidth = clamp((agent.suicide / 0.6) * 100, 0, 100);
        var margin =
          agent.margin === null || agent.margin === undefined
            ? "—"
            : "+" + agent.margin.toFixed(3);
        var params =
          agent.params === 0
            ? "search"
            : agent.params
            ? agent.params.toLocaleString()
            : "—";
        var size =
          agent.sizeKB === 0
            ? "—"
            : agent.sizeKB
            ? agent.sizeKB + " KB"
            : "—";

        return (
          '<article class="' +
          cardClass +
          '">' +
          '<div class="agent-card-head">' +
          '<span class="agent-rank">#' +
          (index + 1) +
          "</span>" +
          '<span class="agent-kind">' +
          esc(agent.kind) +
          " · " +
          esc(agent.role) +
          "</span>" +
          "</div>" +
          '<div class="agent-id">' +
          '<img src="assets/game/robot-' +
          esc(agent.sprite) +
          '.png" alt="" width="38" height="38" loading="lazy">' +
          "<div><h3>" +
          esc(agent.display) +
          "</h3><p>" +
          esc(agent.name) +
          "</p></div>" +
          "</div>" +
          '<p class="agent-score"><strong>' +
          agent.score.toFixed(3) +
          "</strong><span>mean score / round<br>± " +
          agent.ci.toFixed(3) +
          " 95% CI</span></p>" +
          '<p class="agent-note">' +
          esc(agent.note) +
          "</p>" +
          '<div class="agent-bars">' +
          '<div class="metric"><span>Score</span><i style="--w:' +
          scoreWidth.toFixed(1) +
          '%;--bar:var(--teal)"></i><b>' +
          agent.score.toFixed(3) +
          "</b></div>" +
          '<div class="metric"><span>Coins</span><i style="--w:' +
          coinWidth.toFixed(1) +
          '%;--bar:var(--teal)"></i><b>' +
          agent.coins.toFixed(2) +
          "</b></div>" +
          '<div class="metric"><span>Kills</span><i style="--w:' +
          killWidth.toFixed(1) +
          '%;--bar:var(--teal)"></i><b>' +
          agent.kills.toFixed(2) +
          "</b></div>" +
          '<div class="metric metric-danger"><span>Suicide</span><i style="--w:' +
          suicideWidth.toFixed(1) +
          '%;--bar:#ff8a82"></i><b>' +
          (agent.suicide * 100).toFixed(1) +
          "%</b></div>" +
          "</div>" +
          '<dl class="agent-stats">' +
          "<div><dt>Margin</dt><dd>" +
          margin +
          "</dd></div>" +
          "<div><dt>Parameters</dt><dd>" +
          params +
          "</dd></div>" +
          "<div><dt>Model size</dt><dd>" +
          size +
          "</dd></div>" +
          "<div><dt>Action time</dt><dd>" +
          Number(agent.actMs).toFixed(2) +
          " ms</dd></div>" +
          "</dl>" +
          "</article>"
        );
      })
      .join("");
  }

  /* ----------------------------------------------------------
     Experiment chart
     ---------------------------------------------------------- */

  function renderChart() {
    var host = $("[data-chart]");
    if (!host) return;
    if (!stats || !stats.experiments || !stats.experiments.length) {
      host.innerHTML =
        '<p class="chart-empty">The experiment summaries could not be loaded.</p>';
      return;
    }

    var data = stats.experiments;
    var W = 960;
    var H = 480;
    var margin = { left: 46, right: 18, top: 36, bottom: 140 };
    var plotW = W - margin.left - margin.right;
    var plotH = H - margin.top - margin.bottom;
    var maxY = 5.5;
    var band = plotW / data.length;
    var baseY = margin.top + plotH;

    function yFor(value) {
      return baseY - (value / maxY) * plotH;
    }

    var parts = [];
    parts.push(
      '<svg viewBox="0 0 ' +
        W +
        " " +
        H +
        '" role="img" aria-labelledby="chart-title chart-desc">'
    );
    parts.push(
      '<title id="chart-title">Measured score per configuration</title>'
    );
    parts.push(
      '<desc id="chart-desc">Eleven measured evaluations from the final report. ' +
        "Bars show mean score per round; whiskers show the 95% confidence interval over the ten boards.</desc>"
    );

    var groups = [];
    data.forEach(function (item, index) {
      var last = groups[groups.length - 1];
      if (!last || last.name !== item.group) {
        groups.push({ name: item.group, start: index, end: index });
      } else {
        last.end = index;
      }
    });

    groups.forEach(function (group, index) {
      var x = margin.left + group.start * band;
      var width = (group.end - group.start + 1) * band;
      parts.push(
        '<rect class="chart-group' +
          (index % 2 === 1 ? " chart-group-alt" : "") +
          '" x="' +
          x.toFixed(1) +
          '" y="' +
          margin.top +
          '" width="' +
          width.toFixed(1) +
          '" height="' +
          plotH +
          '"></rect>'
      );
      parts.push(
        '<text class="chart-group-label" x="' +
          (x + width / 2).toFixed(1) +
          '" y="' +
          (H - 13) +
          '" text-anchor="middle">' +
          esc(group.name) +
          "</text>"
      );
    });

    for (var tick = 0; tick <= 5; tick += 1) {
      var y = yFor(tick);
      parts.push(
        '<line class="' +
          (tick === 0 ? "chart-zero" : "chart-grid") +
          '" x1="' +
          margin.left +
          '" y1="' +
          y.toFixed(1) +
          '" x2="' +
          (W - margin.right) +
          '" y2="' +
          y.toFixed(1) +
          '"></line>'
      );
      parts.push(
        '<text x="' +
          (margin.left - 9) +
          '" y="' +
          (y + 3).toFixed(1) +
          '" text-anchor="end" font-size="8">' +
          tick +
          "</text>"
      );
    }

    parts.push(
      '<text class="chart-group-label" x="' +
        margin.left +
        '" y="16">SCORE / ROUND</text>'
    );

    data.forEach(function (item, index) {
      var center = margin.left + (index + 0.5) * band;
      var width = Math.min(30, band * 0.52);
      var height = Math.max(1.5, (item.score / maxY) * plotH);
      var y = baseY - height;
      var top = yFor(item.score + item.ci);
      var bottom = yFor(Math.max(0, item.score - item.ci));
      var highlight = item.highlight ? " is-highlight" : "";

      parts.push(
        '<rect class="chart-hit" x="' +
          (center - band / 2).toFixed(1) +
          '" y="' +
          margin.top +
          '" width="' +
          band.toFixed(1) +
          '" height="' +
          plotH +
          '" tabindex="0">' +
          "<title>" +
          esc(item.group + " · " + item.label + " — " + item.score.toFixed(3)) +
          " ± " +
          item.ci.toFixed(3) +
          " (95% CI). Coins " +
          item.coins.toFixed(2) +
          ", suicide rate " +
          (item.suicide * 100).toFixed(1) +
          "%.</title></rect>"
      );
      parts.push(
        '<rect class="chart-bar' +
          highlight +
          '" x="' +
          (center - width / 2).toFixed(1) +
          '" y="' +
          y.toFixed(1) +
          '" width="' +
          width.toFixed(1) +
          '" height="' +
          height.toFixed(1) +
          '"></rect>'
      );
      parts.push(
        '<line class="chart-error" x1="' +
          center.toFixed(1) +
          '" y1="' +
          top.toFixed(1) +
          '" x2="' +
          center.toFixed(1) +
          '" y2="' +
          bottom.toFixed(1) +
          '"></line>'
      );
      parts.push(
        '<line class="chart-error" x1="' +
          (center - 4).toFixed(1) +
          '" y1="' +
          top.toFixed(1) +
          '" x2="' +
          (center + 4).toFixed(1) +
          '" y2="' +
          top.toFixed(1) +
          '"></line>'
      );
      parts.push(
        '<line class="chart-error" x1="' +
          (center - 4).toFixed(1) +
          '" y1="' +
          bottom.toFixed(1) +
          '" x2="' +
          (center + 4).toFixed(1) +
          '" y2="' +
          bottom.toFixed(1) +
          '"></line>'
      );
      parts.push(
        '<text class="chart-value' +
          highlight +
          '" x="' +
          center.toFixed(1) +
          '" y="' +
          (Math.min(top, y) - 6).toFixed(1) +
          '" text-anchor="middle">' +
          item.score.toFixed(3) +
          "</text>"
      );
      parts.push(
        '<text class="chart-id" x="' +
          center.toFixed(1) +
          '" y="' +
          (baseY + 17) +
          '" text-anchor="middle">' +
          esc(item.id) +
          "</text>"
      );
      parts.push(
        '<text class="chart-label" transform="rotate(-42 ' +
          center.toFixed(1) +
          " " +
          (baseY + 30) +
          ')" x="' +
          center.toFixed(1) +
          '" y="' +
          (baseY + 30) +
          '" text-anchor="end">' +
          esc(item.label) +
          "</text>"
      );
    });

    parts.push("</svg>");
    host.innerHTML = parts.join("");
  }

  /* ----------------------------------------------------------
     Source viewer
     ---------------------------------------------------------- */

  var KEYWORDS =
    "False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield|self|np|torch";

  function highlightPython(code) {
    var escaped = code
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    var pattern = new RegExp(
      '("""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|#[^\\n]*|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\')' +
        "|(@[A-Za-z_][\\w.]*)" +
        "|\\b(" +
        KEYWORDS +
        ")\\b" +
        "|\\b(\\d+(?:\\.\\d+)?)\\b",
      "g"
    );
    return escaped.replace(pattern, function (match, string, decorator, keyword, number) {
      if (string) return '<span class="tok-str">' + match + "</span>";
      if (decorator) return '<span class="tok-dec">' + match + "</span>";
      if (keyword) return '<span class="tok-key">' + match + "</span>";
      if (number) return '<span class="tok-num">' + match + "</span>";
      return match;
    });
  }

  function initSource() {
    var tabsHost = $("[data-source-tabs]");
    var codeHost = $("[data-source-code]");
    var pathHost = $("[data-source-path]");
    var linesHost = $("[data-source-lines]");
    var copyButton = $("[data-copy-source]");
    if (!tabsHost || !codeHost) return;

    if (!sourceBundle || !Object.keys(sourceBundle).length) {
      codeHost.innerHTML =
        '<p class="chart-empty">The source bundle could not be loaded.</p>';
      return;
    }

    var labels = Object.keys(sourceBundle);
    var active = labels[0];

    function metaFor(label) {
      var parts = label.split("/");
      var name = parts.pop();
      var dir = parts.join("/") || "root";
      return { name: name, dir: dir };
    }

    tabsHost.innerHTML = labels
      .map(function (label) {
        var meta = metaFor(label);
        return (
          '<button type="button" role="tab" data-source-tab="' +
          esc(label) +
          '" aria-selected="false">' +
          '<span class="tab-name">' +
          esc(meta.name) +
          '</span><span class="tab-dir">' +
          esc(meta.dir) +
          "</span></button>"
        );
      })
      .join("");

    function show(label) {
      active = label;
      var code = sourceBundle[label] || "";
      var lines = code.split("\n");
      if (lines.length && lines[lines.length - 1] === "") lines.pop();
      var gutter = lines
        .map(function (_, index) {
          return index + 1;
        })
        .join("\n");
      codeHost.innerHTML =
        '<pre class="src-gutter" aria-hidden="true">' +
        gutter +
        '</pre><pre class="src-body"><code>' +
        highlightPython(code) +
        "</code></pre>";
      codeHost.scrollTop = 0;
      codeHost.scrollLeft = 0;
      if (pathHost) pathHost.textContent = label;
      if (linesHost) {
        linesHost.textContent =
          lines.length + (lines.length === 1 ? " line" : " lines");
      }
      $$("[data-source-tab]", tabsHost).forEach(function (button) {
        var selected = button.getAttribute("data-source-tab") === label;
        button.classList.toggle("is-active", selected);
        button.setAttribute("aria-selected", selected ? "true" : "false");
      });
    }

    tabsHost.addEventListener("click", function (event) {
      var button = event.target.closest("[data-source-tab]");
      if (!button) return;
      show(button.getAttribute("data-source-tab"));
    });

    if (copyButton) {
      copyButton.addEventListener("click", function () {
        var code = sourceBundle[active] || "";
        function done(ok) {
          var old = copyButton.textContent;
          copyButton.textContent = ok ? "Copied" : "Copy failed";
          window.setTimeout(function () {
            copyButton.textContent = old;
          }, 1600);
        }
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(code).then(
            function () {
              done(true);
            },
            function () {
              done(false);
            }
          );
        } else {
          var area = document.createElement("textarea");
          area.value = code;
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          try {
            done(document.execCommand("copy"));
          } catch (error) {
            done(false);
          }
          document.body.removeChild(area);
        }
      });
    }

    show(active);
  }

  /* ----------------------------------------------------------
     Sound
     ---------------------------------------------------------- */

  var Sound = {
    enabled: true,
    ctx: null,
    lastExplosion: 0,
    init: function () {
      if (!this.ctx) {
        var AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!AudioContext) return;
        this.ctx = new AudioContext();
      }
      if (this.ctx.state === "suspended") this.ctx.resume();
    },
    tone: function (frequency, duration, type, volume, delay, bend) {
      if (!this.ctx) return;
      var ctx = this.ctx;
      var start = ctx.currentTime + (delay || 0);
      var oscillator = ctx.createOscillator();
      var gain = ctx.createGain();
      oscillator.type = type || "square";
      oscillator.frequency.setValueAtTime(frequency, start);
      if (bend) {
        oscillator.frequency.exponentialRampToValueAtTime(
          Math.max(24, bend),
          start + duration
        );
      }
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(volume || 0.04, start + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
      oscillator.connect(gain);
      gain.connect(ctx.destination);
      oscillator.start(start);
      oscillator.stop(start + duration + 0.02);
    },
    coin: function () {
      this.tone(880, 0.06, "square", 0.025, 0);
      this.tone(1320, 0.09, "square", 0.021, 0.055);
    },
    bomb: function () {
      this.tone(130, 0.09, "square", 0.028, 0, 82);
    },
    explosion: function () {
      var now = performance.now();
      if (now - this.lastExplosion < 90) return;
      this.lastExplosion = now;
      this.tone(86, 0.22, "sawtooth", 0.04, 0, 34);
      this.tone(52, 0.26, "triangle", 0.035, 0.01, 28);
    },
    kill: function () {
      this.tone(660, 0.07, "square", 0.025, 0);
      this.tone(990, 0.11, "square", 0.023, 0.06);
    },
    death: function () {
      this.tone(220, 0.12, "sawtooth", 0.035, 0, 120);
      this.tone(110, 0.28, "sawtooth", 0.035, 0.1, 42);
    }
  };

  function initAudio() {
    Sound.init();
  }
  window.addEventListener("pointerdown", initAudio, { once: true });
  window.addEventListener("keydown", initAudio, { once: true });

  /* ----------------------------------------------------------
     Tournament
     ---------------------------------------------------------- */

  var FALLBACK_AGENTS = [
    {
      key: "hope",
      name: "HOPE",
      display: "HOPE",
      sprite: "blue",
      kind: "duelling DQN",
      role: "Submitted agent",
      score: 4.831,
      ci: 0.342,
      params: 6055,
      actMs: 1.34
    },
    {
      key: "linear",
      name: "umut_linear_agent",
      display: "Linear Q",
      sprite: "green",
      kind: "linear Q",
      role: "Highest raw score",
      score: 4.995,
      ci: 0.121,
      params: 150,
      actMs: 0.42
    },
    {
      key: "rule",
      name: "rule_based_agent",
      display: "Rule-based",
      sprite: "pink",
      kind: "search",
      role: "Frozen reference",
      score: 3.317,
      ci: 0.247,
      params: 0,
      actMs: 20.2
    }
  ];

  function initTournament() {
    var canvas = $("[data-canvas]");
    var cabinet = $("[data-cabinet]");
    if (!canvas || !cabinet) return;

    var picker = $("[data-agent-picker]");
    var roundPicker = $("[data-round-picker]");
    var runButton = $("[data-run]");
    var setupNote = $("[data-setup-note]");
    var scoreEl = $("[data-score]");
    var roundEl = $("[data-round]");
    var stepEl = $("[data-step]");
    var statusEl = $("[data-status]");
    var scoreboard = $("[data-scoreboard]");
    var overlay = $("[data-overlay]");
    var overlayKicker = $("[data-overlay-kicker]");
    var overlayTitle = $("[data-overlay-title]");
    var overlayCopy = $("[data-overlay-copy]");
    var overlayAction = $("[data-overlay-action]");
    var overlaySecondary = $("[data-overlay-secondary]");
    var pauseButton = $("[data-pause]");
    var speedButton = $("[data-speed]");
    var preferredSpeed = 1;
    var soundButton = $("[data-sound]");
    var fullscreenButton = $("[data-fullscreen]");
    var toastEl = $("[data-toast]");
    var summaryEl = $("[data-summary]");

    if (!window.BombeRLe) {
      if (overlayTitle) overlayTitle.textContent = "The arena could not load.";
      if (overlayCopy) {
        overlayCopy.textContent =
          "The game engine is unavailable. The report, source and downloads are still below.";
      }
      if (overlayAction) overlayAction.disabled = true;
      if (runButton) runButton.disabled = true;
      return;
    }

    var card = (stats && stats.scorecard) || FALLBACK_AGENTS;
    var playable = ["hope", "linear", "rule"]
      .map(function (key) {
        return card.filter(function (agent) {
          return agent.key === key;
        })[0];
      })
      .filter(Boolean);
    if (!playable.length) playable = FALLBACK_AGENTS;

    var selected =
      playable.filter(function (agent) {
        return agent.key === "hope";
      })[0] || playable[0];
    var rounds = 5;
    var session = null;
    var preview = null;
    var running = false;
    var toastTimer = null;
    var overlayIntent = "run";

    function agentSummary(agent) {
      if (agent.key === "rule") {
        return (
          "Rule-based: BFS to coins and crates. Report score " +
          agent.score.toFixed(3) +
          " ± " +
          agent.ci.toFixed(3) +
          " (95% CI)."
        );
      }
      return (
        agent.display +
        ": " +
        agent.params.toLocaleString() +
        " parameters, " +
        Number(agent.actMs).toFixed(2) +
        " ms per action. Report score " +
        agent.score.toFixed(3) +
        " ± " +
        agent.ci.toFixed(3) +
        " (95% CI)."
      );
    }

    function renderPicker() {
      if (!picker) return;
      picker.innerHTML = playable
        .map(function (agent) {
          return (
            '<button class="agent-choice" type="button" data-agent="' +
            esc(agent.key) +
            '" aria-pressed="' +
            (agent.key === selected.key ? "true" : "false") +
            '">' +
            '<img src="assets/game/robot-' +
            esc(agent.sprite) +
            '.png" alt="" width="24" height="24">' +
            '<span class="agent-choice-text"><strong>' +
            esc(agent.display) +
            "</strong><small>" +
            esc(agent.kind) +
            " · " +
            agent.score.toFixed(3) +
            "</small></span>" +
            "</button>"
          );
        })
        .join("");
      if (setupNote) setupNote.textContent = agentSummary(selected);
    }

    function setLocked(locked) {
      $$("[data-agent]", picker).forEach(function (button) {
        button.disabled = locked;
        button.classList.toggle(
          "is-active",
          button.getAttribute("data-agent") === selected.key
        );
      });
      if (roundPicker) {
        $$("button", roundPicker).forEach(function (button) {
          button.disabled = locked;
          button.classList.toggle(
            "is-active",
            Number(button.getAttribute("data-rounds")) === rounds
          );
          button.setAttribute(
            "aria-pressed",
            Number(button.getAttribute("data-rounds")) === rounds
              ? "true"
              : "false"
          );
        });
      }
      if (runButton) {
        runButton.disabled = locked || !boards || !boards.length;
        runButton.innerHTML = locked
          ? 'Tournament running <span aria-hidden="true">…</span>'
          : 'Run tournament <span aria-hidden="true">→</span>';
      }
    }

    function showToast(message) {
      if (!toastEl) return;
      window.clearTimeout(toastTimer);
      toastEl.hidden = false;
      toastEl.textContent = message;
      toastEl.classList.add("is-visible");
      toastTimer = window.setTimeout(function () {
        toastEl.classList.remove("is-visible");
      }, 1900);
    }

    function showOverlay(options) {
      if (!overlay) return;
      overlay.hidden = false;
      overlay.classList.remove("is-hiding");
      if (overlayKicker) overlayKicker.textContent = options.kicker;
      if (overlayTitle) overlayTitle.innerHTML = options.title;
      if (overlayCopy) overlayCopy.innerHTML = options.copy;
      if (overlayAction) {
        overlayAction.hidden = !options.action;
        overlayAction.innerHTML = options.action
          ? esc(options.action) + ' <span aria-hidden="true">→</span>'
          : "";
        overlayAction.disabled = false;
      }
      if (runButton) runButton.hidden = !!options.action;
      if (overlaySecondary) {
        if (options.secondary) {
          overlaySecondary.hidden = false;
          overlaySecondary.textContent = options.secondary;
        } else {
          overlaySecondary.hidden = true;
          overlaySecondary.textContent = "";
        }
      }
      overlayIntent = options.intent || "run";
    }

    function hideOverlay() {
      if (!overlay) return;
      overlay.classList.add("is-hiding");
      window.setTimeout(function () {
        overlay.hidden = true;
        overlay.classList.remove("is-hiding");
      }, 260);
    }

    function renderScoreboard(agents) {
      if (!scoreboard) return;
      scoreboard.innerHTML = agents
        .map(function (agent) {
          var classes = ["score-row"];
          if (agent.focus) classes.push("is-focus");
          if (agent.dead) classes.push("is-dead");
          return (
            '<div class="' +
            classes.join(" ") +
            '">' +
            '<img src="assets/game/robot-' +
            esc(agent.color) +
            '.png" alt="" width="20" height="20">' +
            '<span class="score-name">' +
            esc(agent.display) +
            "</span>" +
            '<span class="score-val">' +
            pad(agent.score || 0, 2) +
            "</span></div>"
          );
        })
        .join("");
    }

    function previewAgents() {
      return [
        {
          name: selected.name,
          display: selected.display,
          color: "blue",
          score: 0,
          dead: false,
          focus: true
        },
        { name: "rule_based_agent_0", display: "Rule bot 01", color: "green", score: 0 },
        { name: "rule_based_agent_1", display: "Rule bot 02", color: "yellow", score: 0 },
        { name: "rule_based_agent_2", display: "Rule bot 03", color: "pink", score: 0 }
      ];
    }

    function renderPreview() {
      if (!boards || !boards.length) return;
      renderScoreboard(previewAgents());
      if (!preview) preview = new window.BombeRLe.Renderer(canvas);
      var state = window.BombeRLe.createState(
        window.BombeRLe.layoutForBoard(boards[0], selected)
      );
      preview.reset();
      preview.draw(state, performance.now());
    }

    function sync(state, current) {
      var focus = null;
      state.agents.forEach(function (agent) {
        if (agent.name === selected.name) focus = agent;
      });

      if (scoreEl) scoreEl.textContent = pad(focus ? focus.score : 0, 2);
      if (stepEl) stepEl.textContent = pad(state.step, 3);
      if (roundEl) {
        roundEl.textContent =
          Math.min(current.roundIndex + 1, current.totalRounds) +
          "/" +
          current.totalRounds;
      }

      if (statusEl) {
        var label = "READY";
        if (current.finished) label = "DONE";
        else if (current.roundEnded) label = "ROUND";
        else if (current.playing) label = "LIVE";
        else if (state.step > 0) label = "PAUSED";
        statusEl.textContent = label;
        statusEl.classList.toggle("is-danger", false);
        statusEl.classList.toggle("is-win", !!current.finished);
      }

      if (scoreboard) renderScoreboard(state.agents);

      if (pauseButton) {
        pauseButton.disabled = current.finished || current.roundEnded;
        pauseButton.textContent =
          current.playing && !current.finished ? "Pause" : "Resume";
      }
    }

    function renderSummary(current, final) {
      if (!summaryEl) return;
      var data = current.summary();
      if (!data.results.length) {
        summaryEl.hidden = true;
        return;
      }
      var rows = data.results
        .map(function (result) {
          return (
            "<tr" +
            (result.won ? ' class="is-win"' : "") +
            "><td>" +
            result.round +
            "</td><td>" +
            result.seed +
            '</td><td class="num">' +
            result.score +
            '</td><td class="num">' +
            result.coins +
            '</td><td class="num">' +
            result.kills +
            '</td><td class="num">' +
            result.suicides +
            '</td><td class="num">' +
            result.steps +
            "</td></tr>"
          );
        })
        .join("");

      summaryEl.innerHTML =
        '<div class="summary-head">' +
        '<div><p class="kicker">' +
        (final ? "Tournament complete" : "Live tournament log") +
        "</p><h3>" +
        esc(selected.display) +
        " · " +
        data.rounds +
        " round" +
        (data.rounds === 1 ? "" : "s") +
        " · " +
        data.totalScore +
        " pts" +
        "</h3></div>" +
        '<span class="summary-tag">' +
        (final ? "final" : "running") +
        "</span></div>" +
        '<div class="summary-totals">' +
        '<div><span>Avg score</span><strong>' +
        data.meanScore.toFixed(2) +
        "</strong></div>" +
        '<div><span>Coins / round</span><strong>' +
        data.meanCoins.toFixed(2) +
        "</strong></div>" +
        '<div><span>Kills / round</span><strong>' +
        data.meanKills.toFixed(2) +
        "</strong></div>" +
        '<div><span>Suicides / round</span><strong>' +
        data.meanSuicides.toFixed(2) +
        "</strong></div>" +
        '<div><span>Rounds won</span><strong>' +
        data.wins +
        "/" +
        data.rounds +
        "</strong></div>" +
        "</div>" +
        '<div class="summary-table-wrap"><table class="summary-table">' +
        "<thead><tr><th>#</th><th>Board</th><th>Score</th><th>Coins</th>" +
        "<th>Kills</th><th>Suicide</th><th>Steps</th></tr></thead>" +
        "<tbody>" +
        rows +
        "</tbody></table></div>" +
        '<p class="summary-note">Live browser sample. A round stops when your robot is knocked out, so shorter rounds are early exits. The report card is 100 rounds ' +
        "on each of ten boards, so this table is a demonstration, not the published mean.</p>";
      summaryEl.hidden = false;
    }

    function onEvents(events) {
      if (!Sound.enabled) return;
      var focusName = selected.name;
      events.forEach(function (event) {
        if (event.type === "explosion") Sound.explosion();
        if (event.type === "coin" && event.agent === focusName) Sound.coin();
        if (event.type === "bomb" && event.agent === focusName) Sound.bomb();
        if (event.type === "kill" && event.agent === focusName) Sound.kill();
        if (
          (event.type === "death" && event.agent === focusName) ||
          (event.type === "suicide" && event.agent === focusName)
        ) {
          Sound.death();
        }
      });
    }

    function onRound(result, all) {
      showToast(
        "Round " + result.round + " · score " + result.score
      );
      if (session) renderSummary(session, false);
    }

    function onEnd(summary) {
      running = false;
      setLocked(false);
      renderSummary(session, true);
      var report =
        "Report mean " +
        selected.score.toFixed(3) +
        " ± " +
        selected.ci.toFixed(3) +
        " (95% CI). ";
      showOverlay({
        kicker:
          "Tournament complete · " +
          summary.rounds +
          " round" +
          (summary.rounds === 1 ? "" : "s"),
        title:
          esc(selected.display) +
          " averaged <em>" +
          summary.meanScore.toFixed(2) +
          "</em> points.",
        copy:
          "<strong>" +
          summary.totalScore +
          "</strong> points in total. <strong>" +
          summary.meanCoins.toFixed(2) +
          "</strong> coins and <strong>" +
          summary.meanKills.toFixed(2) +
          "</strong> kills per round, <strong>" +
          summary.meanSuicides.toFixed(2) +
          "</strong> suicides, <strong>" +
          summary.wins +
          "</strong> of " +
          summary.rounds +
          " rounds won. " +
          report +
          "This is a live browser sample, not the 100-round evaluation.",
        action: "Run it again",
        secondary: "Change agent",
        intent: "again"
      });
    }

    function destroySession() {
      if (!session) return;
      session.destroy();
      session = null;
    }

    function startTournament() {
      if (!boards || !boards.length) {
        showToast("Board data unavailable");
        return;
      }
      destroySession();
      hideOverlay();
      if (summaryEl) summaryEl.hidden = true;
      running = true;
      setLocked(true);
      session = new window.BombeRLe.TournamentSession({
        canvas: canvas,
        boards: boards,
        selected: selected,
        rounds: rounds,
        speed: preferredSpeed,
        onUpdate: sync,
        onRound: onRound,
        onEnd: onEnd,
        onEvents: onEvents
      });
      if (speedButton) speedButton.textContent = "Speed: " + preferredSpeed + "×";
      showToast(
        selected.display +
          " · " +
          rounds +
          " round" +
          (rounds === 1 ? "" : "s") +
          " vs 3 rule bots"
      );
    }

    function openSetup() {
      destroySession();
      running = false;
      setLocked(false);
      if (runButton) runButton.hidden = false;
      hideOverlay();
      if (summaryEl) summaryEl.hidden = true;
      if (pauseButton) {
        pauseButton.disabled = true;
        pauseButton.textContent = "Pause";
      }
      if (scoreEl) scoreEl.textContent = "00";
      if (stepEl) stepEl.textContent = "000";
      if (roundEl) roundEl.textContent = "–/–";
      if (statusEl) {
        statusEl.textContent = "READY";
        statusEl.classList.remove("is-win", "is-danger");
      }
      renderPreview();
      var focus = $("[data-agent]", picker);
      if (focus) focus.focus();
      showToast("Pick an agent");
    }

    renderPicker();
    setLocked(false);

    if (picker) {
      picker.addEventListener("click", function (event) {
        var button = event.target.closest("[data-agent]");
        if (!button || button.disabled) return;
        var key = button.getAttribute("data-agent");
        var next = playable.filter(function (agent) {
          return agent.key === key;
        })[0];
        if (!next) return;
        selected = next;
        renderPicker();
        setLocked(false);
        renderPreview();
        showToast(next.display + " selected");
      });
    }

    if (roundPicker) {
      roundPicker.addEventListener("click", function (event) {
        var button = event.target.closest("[data-rounds]");
        if (!button || button.disabled) return;
        rounds = Number(button.getAttribute("data-rounds")) || 5;
        setLocked(false);
      });
    }

    if (runButton) {
      runButton.addEventListener("click", startTournament);
    }

    if (overlayAction) {
      overlayAction.addEventListener("click", function () {
        if (overlayIntent === "again") startTournament();
        else startTournament();
      });
    }

    if (overlaySecondary) {
      overlaySecondary.addEventListener("click", openSetup);
    }

    if (pauseButton) {
      pauseButton.addEventListener("click", function () {
        if (!session || session.finished) return;
        if (session.playing) {
          session.pause();
          showToast("Tournament paused");
        } else {
          session.resume();
          showToast("Tournament resumed");
        }
      });
    }

    if (speedButton) {
      speedButton.addEventListener("click", function () {
        var current = session ? session.speed : preferredSpeed;
        var next = current === 1 ? 2 : current === 2 ? 4 : 1;
        preferredSpeed = next;
        if (session) session.setSpeed(next);
        speedButton.textContent = "Speed: " + next + "×";
        showToast("Speed: " + next + "×");
      });
    }

    function setSound(enabled, silent) {
      Sound.enabled = enabled;
      if (soundButton) {
        soundButton.setAttribute("aria-pressed", enabled ? "true" : "false");
        soundButton.textContent = enabled ? "Sound on" : "Sound off";
      }
      if (silent) return;
      if (enabled) {
        Sound.init();
        showToast("Sound on");
      } else {
        showToast("Sound off");
      }
    }

    if (soundButton) {
      setSound(true, true);
      soundButton.addEventListener("click", function () {
        setSound(!Sound.enabled);
      });
    }

    if (fullscreenButton) {
      fullscreenButton.addEventListener("click", function () {
        if (document.fullscreenElement) {
          document.exitFullscreen();
        } else if (cabinet.requestFullscreen) {
          cabinet.requestFullscreen().catch(function () {
            showToast("Fullscreen unavailable");
          });
        } else {
          showToast("Fullscreen unavailable");
        }
      });
    }

    window.addEventListener("keydown", function (event) {
      var target = event.target;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.key.toLowerCase() === "p" && !event.repeat) {
        if (!session || session.finished) return;
        event.preventDefault();
        if (session.playing) session.pause();
        else session.resume();
      }
    });

    renderPreview();
    showOverlay({
      kicker: "Classic · 4 agents · 400 steps",
      title: "Pick an agent.<br>Run the tournament.",
      copy:
        "HOPE and Linear Q are the real trained NumPy policies, running in the browser. " +
        "The other three robots are the original rule-based agents. " +
        "Each round runs until your robot is knocked out or the 400-step limit.",
      action: "",
      secondary: "",
      intent: "run"
    });
  }

  /* ----------------------------------------------------------
     Replay section
     ---------------------------------------------------------- */

  function initReplay() {
    var canvas = $("[data-replay-canvas]");
    var section = $("#replay");
    if (!canvas || !window.BombeRLe || !replayData) {
      var progress = $("[data-replay-progress]");
      if (progress) progress.textContent = "replay data unavailable";
      return;
    }

    var progressEl = $("[data-replay-progress]");
    var toggleButton = $("[data-replay-toggle]");
    var restartButton = $("[data-replay-restart]");
    var loopButton = $("[data-replay-loop]");
    var endOverlay = $("[data-replay-end]");
    var speedButtons = $$("[data-replay-speed]");
    var autostarted = false;

    var session = new window.BombeRLe.ArenaSession({
      canvas: canvas,
      recording: replayData,
      mode: "watch",
      onUpdate: sync,
      onEnd: onEnd
    });

    function sync(state, current) {
      if (progressEl) {
        var text =
          "step " +
          pad(state.step, 3) +
          " / " +
          replayData.steps;
        if (current.ended && current.verified) text += " · verified";
        progressEl.textContent = text;
      }
      if (toggleButton) {
        var label = current.playing
          ? "Pause replay"
          : current.ended
            ? "Replay again"
            : "Play replay";
        toggleButton.textContent = label;
        toggleButton.setAttribute("aria-pressed", current.playing ? "true" : "false");
      }
      speedButtons.forEach(function (button) {
        button.classList.toggle(
          "is-active",
          Number(button.getAttribute("data-replay-speed")) === current.speed
        );
      });
    }

    function verify(state) {
      var ok = Object.keys(replayData.finalScores).every(function (name) {
        var agent = state.agents.filter(function (item) {
          return item.name === name;
        })[0];
        return agent && agent.score === replayData.finalScores[name];
      });
      if (!ok) console.warn("[BombeRLe] replay score mismatch");
      return ok;
    }

    function onEnd(state) {
      var candidate = state.agents.filter(function (agent) {
        return agent.name === replayData.agent;
      })[0];
      var ok = verify(state);
      session.verified = ok;
      var heading = $("h3", endOverlay);
      if (heading) {
        heading.textContent =
          "Score " +
          (candidate ? candidate.score : replayData.finalScores[replayData.agent]) +
          " · " +
          (ok ? "verified against the recorded round" : "replay complete");
      }
      if (endOverlay) endOverlay.hidden = false;
      sync(state, session);
    }

    function restart() {
      if (endOverlay) endOverlay.hidden = true;
      session.restart();
    }

    if (toggleButton) {
      toggleButton.addEventListener("click", function () {
        if (session.ended) {
          restart();
        } else {
          session.toggle();
        }
      });
    }
    if (restartButton) {
      restartButton.addEventListener("click", restart);
    }
    if (loopButton) {
      loopButton.addEventListener("click", restart);
    }

    speedButtons.forEach(function (button) {
      button.addEventListener("click", function () {
        session.setSpeed(Number(button.getAttribute("data-replay-speed")));
        speedButtons.forEach(function (other) {
          other.classList.toggle("is-active", other === button);
        });
      });
    });

    sync(session.state, session);

    if (!reducedMotion && "IntersectionObserver" in window && section) {
      var observer = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting && !autostarted) {
              autostarted = true;
              session.start();
              observer.disconnect();
            }
          });
        },
        { threshold: 0.28 }
      );
      observer.observe(section);
    }
  }

  /* ----------------------------------------------------------
     Boot
     ---------------------------------------------------------- */

  function boot() {
    renderRoster();
    renderChart();
    initSource();
    initReveal();
    initTournament();
    initReplay();
  }

  if (window.BombeRLe && window.BombeRLe.loadAssets) {
    window.BombeRLe.loadAssets().then(boot, boot);
  } else {
    boot();
  }
})();
