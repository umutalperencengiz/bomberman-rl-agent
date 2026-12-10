/* ============================================================
   BombeRLe — page controller
   Renders the generated data, wires the arena and the replay.
   ============================================================ */

(function () {
  "use strict";

  document.documentElement.classList.add("js");

  var stats = window.BOMB_STATS || null;
  var sourceBundle = window.BOMB_SOURCE || null;
  var replayData = window.BOMB_REPLAY || null;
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
     Scorecard
     ---------------------------------------------------------- */

  function renderRoster() {
    var host = $("[data-roster]");
    var zooHost = $("[data-zoo]");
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
        if (agent.key === "irmak") cardClass += " is-candidate";
        if (agent.key === "rule") cardClass += " is-baseline";
        var scoreWidth = clamp((agent.score / 5.5) * 100, 0, 100);
        var coinWidth = clamp((agent.coins / 3.5) * 100, 0, 100);
        var suicideWidth = clamp((agent.suicide / 0.5) * 100, 0, 100);
        var survivalWidth = clamp((agent.survival / 400) * 100, 0, 100);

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
          "</strong><span>mean score / round</span></p>" +
          '<p class="agent-note">' +
          esc(agent.note) +
          "</p>" +
          '<div class="agent-bars">' +
          '<div class="metric"><span>Score</span><i style="--w:' +
          scoreWidth.toFixed(1) +
          '%;--bar:var(--teal)"></i><b>' +
          agent.score.toFixed(2) +
          "</b></div>" +
          '<div class="metric"><span>Coins</span><i style="--w:' +
          coinWidth.toFixed(1) +
          '%;--bar:var(--teal)"></i><b>' +
          agent.coins.toFixed(2) +
          "</b></div>" +
          '<div class="metric"><span>Suicide</span><i style="--w:' +
          suicideWidth.toFixed(1) +
          '%;--bar:#ff8a82"></i><b>' +
          (agent.suicide * 100).toFixed(1) +
          "%</b></div>" +
          '<div class="metric"><span>Survival</span><i style="--w:' +
          survivalWidth.toFixed(1) +
          '%;--bar:var(--teal)"></i><b>' +
          Math.round(agent.survival) +
          "</b></div>" +
          "</div>" +
          '<dl class="agent-stats">' +
          "<div><dt>Eliminations</dt><dd>" +
          agent.kills.toFixed(2) +
          "</dd></div>" +
          "<div><dt>Invalid acts</dt><dd>" +
          (agent.invalid * 100).toFixed(1) +
          "%</dd></div>" +
          "<div><dt>Action time</dt><dd>" +
          agent.actMs.toFixed(1) +
          " ms</dd></div>" +
          "<div><dt>Rounds · seeds</dt><dd>" +
          agent.rounds +
          " · " +
          agent.seeds +
          "</dd></div>" +
          "</dl>" +
          "</article>"
        );
      })
      .join("");

    if (zooHost && stats.zoo) {
      zooHost.innerHTML = stats.zoo
        .map(function (item) {
          return (
            "<span>" +
            esc(item.name) +
            "<em>" +
            esc(item.role) +
            "</em></span>"
          );
        })
        .join("");
    }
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
      '<title id="chart-title">EK-2 score per configuration</title>'
    );
    parts.push(
      '<desc id="chart-desc">Thirteen EK-2 configurations from E15 to E19. ' +
        "Bars show mean score per round; whiskers show standard error of the mean.</desc>"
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
      var top = yFor(item.score + item.sem);
      var bottom = yFor(Math.max(0, item.score - item.sem));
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
          item.sem.toFixed(3) +
          " (SEM). Coins " +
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
          item.score.toFixed(2) +
          "</text>"
      );
      parts.push(
        '<text class="chart-id" x="' +
          center.toFixed(1) +
          '" y="' +
          (baseY + 17) +
          '" text-anchor="middle">' +
          esc(item.id.split("_")[0]) +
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
     Hero arena
     ---------------------------------------------------------- */

  var cabinets = {
    hero: null,
    replay: null
  };

  function initHero() {
    var canvas = $("[data-canvas]");
    var cabinet = $("[data-cabinet]");
    if (!canvas || !cabinet) return;
    if (!window.BombeRLe || !replayData) {
      var title = $("[data-overlay-title]");
      var copy = $("[data-overlay-copy]");
      var action = $("[data-overlay-action]");
      if (title) title.textContent = "Replay data unavailable.";
      if (copy) {
        copy.textContent =
          "The generated round could not be loaded. The source, downloads and results are still available below.";
      }
      if (action) action.disabled = true;
      return;
    }

    var scoreEl = $("[data-score]");
    var stepEl = $("[data-step]");
    var modeEl = $("[data-mode-label]");
    var statusEl = $("[data-status]");
    var scoreboard = $("[data-scoreboard]");
    var overlay = $("[data-overlay]");
    var overlayKicker = $("[data-overlay-kicker]");
    var overlayTitle = $("[data-overlay-title]");
    var overlayCopy = $("[data-overlay-copy]");
    var overlayAction = $("[data-overlay-action]");
    var overlaySecondary = $("[data-overlay-secondary]");
    var pauseButton = $("[data-pause]");
    var soundButton = $("[data-sound]");
    var restartButton = $("[data-restart]");
    var fullscreenButton = $("[data-fullscreen]");
    var toastEl = $("[data-toast]");
    var modeButtons = $$("[data-mode]");
    var watchButton = $("[data-watch]");
    var playAgain = $("[data-play-again]");
    var endTimer = null;
    var toastTimer = null;
    var overlayActionMode = "start-play";

    var session = new window.BombeRLe.ArenaSession({
      canvas: canvas,
      recording: replayData,
      playLayout: window.BombeRLe.layoutForPlay(replayData),
      mode: "play",
      onUpdate: sync,
      onEnd: onEnd,
      onEvents: onEvents
    });
    cabinets.hero = session;

    function focusAgent(state, current) {
      var mode = current ? current.mode : session.mode;
      if (mode === "play") {
        return state.agents.filter(function (agent) {
          return agent.human;
        })[0];
      }
      return state.agents.filter(function (agent) {
        return agent.name === replayData.agent;
      })[0];
    }

    function sync(state, current) {
      var focus = focusAgent(state, current);
      if (scoreEl) scoreEl.textContent = pad(focus ? focus.score : 0, 2);
      if (stepEl) stepEl.textContent = pad(state.step, 3);
      if (modeEl) modeEl.textContent = current.mode === "watch" ? "WATCH" : "PLAY";

      if (statusEl) {
        var dead = focus && focus.dead;
        var label = "READY";
        if (current.ended) label = dead ? "OUT" : "DONE";
        else if (current.playing) label = "LIVE";
        else if (state.step > 0) label = "PAUSED";
        statusEl.textContent = label;
        statusEl.classList.toggle("is-danger", !!dead && current.ended);
        statusEl.classList.toggle("is-win", !!current.ended && !dead);
      }

      if (scoreboard) {
        scoreboard.innerHTML = state.agents
          .map(function (agent) {
            var classes = ["score-row"];
            if (agent.human) classes.push("is-you");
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
              pad(agent.score, 2) +
              "</span></div>"
            );
          })
          .join("");
      }

      if (pauseButton) {
        pauseButton.disabled = current.ended;
        pauseButton.textContent = current.playing ? "Pause" : "Resume";
      }

      modeButtons.forEach(function (button) {
        var active = button.getAttribute("data-mode") === current.mode;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", active ? "true" : "false");
      });

      if (current.mode === "watch" && current.ended) {
        current.verified = verifyWatch(current);
      }
    }

    function verifyWatch(current) {
      if (!replayData || !replayData.finalScores) return false;
      var ok = Object.keys(replayData.finalScores).every(function (name) {
        var agent = current.state.agents.filter(function (item) {
          return item.name === name;
        })[0];
        return agent && agent.score === replayData.finalScores[name];
      });
      if (!ok) {
        console.warn(
          "[BombeRLe] replay score mismatch",
          current.state.agents.map(function (agent) {
            return agent.name + ": " + agent.score;
          }),
          replayData.finalScores
        );
      }
      return ok;
    }

    function onEvents(events) {
      if (session.mode === "watch" || !Sound.enabled) return;
      var focus = session.state.agents.filter(function (agent) {
        return agent.human;
      })[0];
      if (!focus) return;
      events.forEach(function (event) {
        if (event.type === "coin" && event.agent === focus.name) Sound.coin();
        if (event.type === "bomb" && event.agent === focus.name) Sound.bomb();
        if (event.type === "explosion") Sound.explosion();
        if (event.type === "kill" && event.agent === focus.name) Sound.kill();
        if (
          (event.type === "death" && event.agent === focus.name) ||
          (event.type === "suicide" && event.agent === focus.name)
        ) {
          Sound.death();
        }
      });
    }

    function showToast(message) {
      if (!toastEl) return;
      window.clearTimeout(toastTimer);
      toastEl.hidden = false;
      toastEl.textContent = message;
      toastEl.classList.add("is-visible");
      toastTimer = window.setTimeout(function () {
        toastEl.classList.remove("is-visible");
      }, 1800);
    }

    function showOverlay(options) {
      window.clearTimeout(endTimer);
      if (!overlay) return;
      overlay.hidden = false;
      overlay.classList.remove("is-hiding");
      if (overlayKicker) overlayKicker.textContent = options.kicker;
      if (overlayTitle) overlayTitle.textContent = options.title;
      if (overlayCopy) overlayCopy.innerHTML = options.copy;
      if (overlayAction) {
        overlayAction.innerHTML =
          esc(options.action) + ' <span aria-hidden="true">→</span>';
        overlayAction.disabled = false;
      }
      if (overlaySecondary) {
        if (options.secondary) {
          overlaySecondary.hidden = false;
          overlaySecondary.textContent = options.secondary;
        } else {
          overlaySecondary.hidden = true;
          overlaySecondary.textContent = "";
        }
      }
      overlayActionMode = options.intent;
    }

    function hideOverlay() {
      if (!overlay) return;
      window.clearTimeout(endTimer);
      overlay.classList.add("is-hiding");
      endTimer = window.setTimeout(function () {
        overlay.hidden = true;
        overlay.classList.remove("is-hiding");
      }, 260);
    }

    function startMode(mode, autostart) {
      window.clearTimeout(endTimer);
      if (session.mode !== mode) session.setMode(mode);
      else session.reset();
      if (autostart !== false) {
        session.armed = true;
        session.start();
        hideOverlay();
        try {
          canvas.focus({ preventScroll: true });
        } catch (error) {
          canvas.focus();
        }
      } else {
        sync(session.state, session);
      }
    }

    function onEnd(state) {
      var focus = focusAgent(state, session);
      window.clearTimeout(endTimer);
      endTimer = window.setTimeout(function () {
        if (session.mode === "play") {
          var agents = state.agents.slice().sort(function (a, b) {
            return b.score - a.score;
          });
          var rank =
            agents.findIndex(function (agent) {
              return agent.human;
            }) + 1;
          var dead = focus && focus.dead;
          showOverlay({
            kicker: dead ? "Round over · eliminated" : "Round over · 400 steps",
            title: dead
              ? "Blown up at step " + state.step + "."
              : "You survived all 400 steps.",
            copy:
              "Score <strong>" +
              (focus ? focus.score : 0) +
              "</strong> · " +
              (focus ? focus.coins : 0) +
              " coins · " +
              (focus ? focus.kills : 0) +
              " eliminations · rank " +
              rank +
              " of 4. The rule bots do not wait around.",
            action: "Run it again",
            secondary: "Watch the recorded agent",
            intent: "again-play"
          });
        } else {
          var candidate = state.agents.filter(function (agent) {
            return agent.name === replayData.agent;
          })[0];
          var verified = verifyWatch(session);
          showOverlay({
            kicker: "Recorded round · seed 19",
            title:
              "The candidate finishes on " +
              (candidate ? candidate.score : replayData.finalScores[replayData.agent]) +
              " points.",
            copy:
              "Three coins, two eliminations, zero suicides, 400 steps. " +
              (verified
                ? "The browser simulation reproduced the recorded score exactly."
                : "The replay score could not be verified against the recorded result."),
            action: "Replay the round",
            secondary: "Take control",
            intent: "again-watch"
          });
        }
      }, 760);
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

    modeButtons.forEach(function (button) {
      button.addEventListener("click", function () {
        var mode = button.getAttribute("data-mode");
        if (mode === session.mode && session.playing && !session.ended) {
          button.blur();
          return;
        }
        startMode(mode, true);
        showToast(mode === "watch" ? "Watching seed 19" : "Your round");
      });
    });

    if (watchButton) {
      watchButton.addEventListener("click", function () {
        startMode("watch", true);
        showToast("Watching seed 19");
      });
    }

    if (overlayAction) {
      overlayAction.addEventListener("click", function () {
        if (overlayActionMode === "again-play") {
          startMode("play", true);
        } else if (overlayActionMode === "again-watch") {
          startMode("watch", true);
        } else if (overlayActionMode === "start-watch") {
          startMode("watch", true);
        } else {
          startMode("play", true);
        }
      });
    }

    if (overlaySecondary) {
      overlaySecondary.addEventListener("click", function () {
        if (overlayActionMode === "again-play") startMode("watch", true);
        else if (overlayActionMode === "again-watch") startMode("play", true);
        else startMode("play", true);
      });
    }

    if (pauseButton) {
      pauseButton.addEventListener("click", function () {
        if (session.mode === "play") {
          session.toggle();
          showToast(session.playing ? "Running" : "Paused");
        } else if (session.ended) {
          startMode("watch", true);
        } else {
          session.toggle();
          showToast(session.playing ? "Replay running" : "Replay paused");
        }
      });
    }

    if (restartButton) {
      restartButton.addEventListener("click", function () {
        startMode(session.mode, true);
        showToast(session.mode === "watch" ? "Replay restarted" : "Round restarted");
      });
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

    if (playAgain) {
      playAgain.addEventListener("click", function (event) {
        event.preventDefault();
        startMode("play", true);
        document.getElementById("play").scrollIntoView({
          behavior: reducedMotion ? "auto" : "smooth",
          block: "start"
        });
      });
    }

    var keyMap = {
      arrowup: "UP",
      w: "UP",
      arrowdown: "DOWN",
      s: "DOWN",
      arrowleft: "LEFT",
      a: "LEFT",
      arrowright: "RIGHT",
      d: "RIGHT"
    };

    window.addEventListener("keydown", function (event) {
      if (!session.armed) return;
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
      var key = event.key.toLowerCase();
      if (keyMap[key] && session.mode === "play") {
        event.preventDefault();
        session.setDirection(keyMap[key]);
      } else if (key === " " || key === "spacebar") {
        if (session.mode === "play") {
          event.preventDefault();
          if (!event.repeat) session.queueBomb();
        }
      } else if (key === "p") {
        event.preventDefault();
        if (!event.repeat) session.toggle();
      } else if (key === "r") {
        event.preventDefault();
        if (!event.repeat) startMode(session.mode, true);
      }
    });

    window.addEventListener("keyup", function (event) {
      if (!session.armed) return;
      var key = event.key.toLowerCase();
      if (keyMap[key]) session.clearDirection(keyMap[key]);
    });

    canvas.addEventListener("pointerdown", function () {
      session.armed = true;
    });

    document.addEventListener("pointerdown", function (event) {
      if (cabinet.contains(event.target)) return;
      session.armed = false;
    });

    /* Touch joystick */
    var joystick = $("[data-joystick]");
    var thumb = $("[data-joystick-thumb]");
    var castButton = $("[data-cast]");
    var joystickPointer = null;

    function resetThumb() {
      if (thumb) thumb.style.transform = "translate(0px, 0px)";
    }

    function moveJoystick(event) {
      if (!joystick || !session.playing || session.mode !== "play") return;
      var rect = joystick.getBoundingClientRect();
      var dx = event.clientX - (rect.left + rect.width / 2);
      var dy = event.clientY - (rect.top + rect.height / 2);
      var max = rect.width * 0.3;
      var distance = Math.sqrt(dx * dx + dy * dy);
      var ratio = distance > max ? max / distance : 1;
      var tx = dx * ratio;
      var ty = dy * ratio;
      if (thumb) {
        thumb.style.transform =
          "translate(" + tx.toFixed(1) + "px, " + ty.toFixed(1) + "px)";
      }
      if (distance < 7) {
        session.clearDirection();
        return;
      }
      if (Math.abs(dx) > Math.abs(dy)) {
        session.setDirection(dx > 0 ? "RIGHT" : "LEFT");
      } else {
        session.setDirection(dy > 0 ? "DOWN" : "UP");
      }
    }

    if (joystick) {
      joystick.addEventListener("pointerdown", function (event) {
        if (!session.playing) {
          if (!session.ended && session.state.step === 0) startMode("play", true);
          return;
        }
        joystickPointer = event.pointerId;
        if (joystick.setPointerCapture) {
          joystick.setPointerCapture(event.pointerId);
        }
        event.preventDefault();
        moveJoystick(event);
      });
      joystick.addEventListener("pointermove", function (event) {
        if (joystickPointer !== event.pointerId) return;
        event.preventDefault();
        moveJoystick(event);
      });
      function endJoystick(event) {
        if (joystickPointer !== event.pointerId) return;
        joystickPointer = null;
        session.clearDirection();
        resetThumb();
      }
      joystick.addEventListener("pointerup", endJoystick);
      joystick.addEventListener("pointercancel", endJoystick);
    }

    if (castButton) {
      castButton.addEventListener("click", function () {
        if (!session.playing) {
          if (!session.ended && session.state.step === 0) startMode("play", true);
          return;
        }
        session.queueBomb();
      });
    }

    /* Initial state */
    sync(session.state, session);
    showOverlay({
      kicker: "Classic · seed 19 arena",
      title: "Four robots. One arena.",
      copy:
        "Collect coins. Drop bombs. The other three robots are the original rule-based agents. One hit ends your round.",
      action: "Start the round",
      secondary: "",
      intent: "start-play"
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
    cabinets.replay = session;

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
    initHero();
    initReplay();
  }

  if (window.BombeRLe && window.BombeRLe.loadAssets) {
    window.BombeRLe.loadAssets().then(boot, boot);
  } else {
    boot();
  }
})();
