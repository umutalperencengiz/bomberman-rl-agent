/* ============================================================
   BombeRLe — arena engine, rule-based bot and Canvas renderer
   A dependency-free port of the original 17 × 17 environment.
   ============================================================ */

(function (global) {
  "use strict";

  var COLS = 17;
  var ROWS = 17;
  var TILE = 30;
  var BOARD = COLS * TILE;
  var MAX_STEPS = 400;
  var BOMB_TIMER = 4;
  var BOMB_POWER = 3;
  var EXPLOSION_TIMER = 2;
  var ACTION_ORDER = ["UP", "RIGHT", "DOWN", "LEFT", "WAIT", "BOMB"];

  var SPRITE_PATHS = {
    wall: "assets/game/wall.png",
    crate: "assets/game/crate.png",
    coin: "assets/game/coin.png",
    "robot-blue": "assets/game/robot-blue.png",
    "robot-green": "assets/game/robot-green.png",
    "robot-yellow": "assets/game/robot-yellow.png",
    "robot-pink": "assets/game/robot-pink.png",
    "bomb-blue": "assets/game/bomb-blue.png",
    "bomb-green": "assets/game/bomb-green.png",
    "bomb-yellow": "assets/game/bomb-yellow.png",
    "bomb-pink": "assets/game/bomb-pink.png",
    "explosion-0": "assets/game/explosion-0.png",
    "explosion-1": "assets/game/explosion-1.png",
    "explosion-2": "assets/game/explosion-2.png",
    "explosion-3": "assets/game/explosion-3.png",
    "smoke-0": "assets/game/smoke-0.png",
    "smoke-1": "assets/game/smoke-1.png"
  };

  var images = {};
  var assetPromise = null;

  function loadAssets() {
    if (assetPromise) return assetPromise;
    var entries = Object.keys(SPRITE_PATHS).map(function (key) {
      return new Promise(function (resolve) {
        var img = new Image();
        img.decoding = "async";
        img.onload = function () {
          images[key] = img;
          resolve();
        };
        img.onerror = function () {
          images[key] = null;
          resolve();
        };
        img.src = SPRITE_PATHS[key];
      });
    });
    assetPromise = Promise.all(entries);
    return assetPromise;
  }

  /* ----------------------------------------------------------
     Deterministic random helpers
     ---------------------------------------------------------- */

  function hashSeed(value) {
    var text = String(value);
    var hash = 2166136261;
    for (var i = 0; i < text.length; i += 1) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    return hash >>> 0;
  }

  function makeRng(seed) {
    var a = typeof seed === "number" ? seed >>> 0 : hashSeed(seed);
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffle(array, rng) {
    for (var i = array.length - 1; i > 0; i -= 1) {
      var j = Math.floor(rng() * (i + 1));
      var tmp = array[i];
      array[i] = array[j];
      array[j] = tmp;
    }
    return array;
  }

  function keyOf(x, y) {
    return x + "," + y;
  }

  /* ----------------------------------------------------------
     World state
     ---------------------------------------------------------- */

  function createState(layout) {
    var coins = layout.coins.map(function (coin) {
      var x = coin[0];
      var y = coin[1];
      var collectable =
        typeof coin.collectable === "boolean"
          ? coin.collectable
          : typeof coin[2] === "boolean"
          ? coin[2]
          : layout.arena[x][y] === 0;
      return {
        x: x,
        y: y,
        collectable: collectable
      };
    });

    var agents = layout.agents.map(function (agent) {
      return {
        name: agent.name,
        display: agent.display || agent.name,
        color: agent.color || "blue",
        human: !!agent.human,
        x: agent.start[0],
        y: agent.start[1],
        focus: !!agent.focus,
        score: 0,
        kills: 0,
        suicides: 0,
        coins: 0,
        steps: 0,
        bombsLeft: true,
        dead: false
      };
    });

    return {
      arena: layout.arena.map(function (row) {
        return row.slice();
      }),
      coins: coins,
      agents: agents,
      bombs: [],
      explosions: [],
      step: 0,
      over: false,
      arenaVersion: 0
    };
  }

  function activeAgents(state) {
    return state.agents.filter(function (agent) {
      return !agent.dead;
    });
  }

  function agentByName(state, name) {
    for (var i = 0; i < state.agents.length; i += 1) {
      if (state.agents[i].name === name) return state.agents[i];
    }
    return null;
  }

  function tileIsFree(state, x, y) {
    if (x < 0 || x >= COLS || y < 0 || y >= ROWS) return false;
    if (state.arena[x][y] !== 0) return false;
    var i;
    for (i = 0; i < state.bombs.length; i += 1) {
      if (state.bombs[i].x === x && state.bombs[i].y === y) return false;
    }
    for (i = 0; i < state.agents.length; i += 1) {
      var agent = state.agents[i];
      if (!agent.dead && agent.x === x && agent.y === y) return false;
    }
    return true;
  }

  function blastCoords(state, x, y) {
    var coords = [[x, y]];
    var i;
    for (i = 1; i <= BOMB_POWER; i += 1) {
      if (state.arena[x + i][y] === -1) break;
      coords.push([x + i, y]);
    }
    for (i = 1; i <= BOMB_POWER; i += 1) {
      if (state.arena[x - i][y] === -1) break;
      coords.push([x - i, y]);
    }
    for (i = 1; i <= BOMB_POWER; i += 1) {
      if (state.arena[x][y + i] === -1) break;
      coords.push([x, y + i]);
    }
    for (i = 1; i <= BOMB_POWER; i += 1) {
      if (state.arena[x][y - i] === -1) break;
      coords.push([x, y - i]);
    }
    return coords;
  }

  function performAction(state, agent, action, events) {
    if (action === "UP" && tileIsFree(state, agent.x, agent.y - 1)) {
      agent.y -= 1;
    } else if (action === "DOWN" && tileIsFree(state, agent.x, agent.y + 1)) {
      agent.y += 1;
    } else if (action === "LEFT" && tileIsFree(state, agent.x - 1, agent.y)) {
      agent.x -= 1;
    } else if (action === "RIGHT" && tileIsFree(state, agent.x + 1, agent.y)) {
      agent.x += 1;
    } else if (action === "BOMB" && agent.bombsLeft) {
      state.bombs.push({
        x: agent.x,
        y: agent.y,
        owner: agent.name,
        timer: BOMB_TIMER,
        active: true
      });
      agent.bombsLeft = false;
      events.push({ type: "bomb", agent: agent.name, x: agent.x, y: agent.y });
    }
  }

  function progressExplosions(state) {
    var remaining = [];
    for (var i = 0; i < state.explosions.length; i += 1) {
      var explosion = state.explosions[i];
      explosion.timer -= 1;
      if (explosion.timer <= 0) {
        explosion.stage += 1;
        if (explosion.stage === 1) {
          var owner = agentByName(state, explosion.owner);
          if (owner) owner.bombsLeft = true;
          explosion.timer = 2;
        } else if (explosion.stage >= 2) {
          explosion.stage = null;
        }
      }
      if (explosion.stage !== null) remaining.push(explosion);
    }
    state.explosions = remaining;
  }

  function updateBombs(state, events) {
    var remaining = [];
    for (var i = 0; i < state.bombs.length; i += 1) {
      var bomb = state.bombs[i];
      if (bomb.timer <= 0) {
        var coords = blastCoords(state, bomb.x, bomb.y);
        for (var c = 0; c < coords.length; c += 1) {
          var x = coords[c][0];
          var y = coords[c][1];
          if (state.arena[x][y] === 1) {
            state.arena[x][y] = 0;
            state.arenaVersion += 1;
            events.push({ type: "crate", agent: bomb.owner, x: x, y: y });
            for (var ci = 0; ci < state.coins.length; ci += 1) {
              var coin = state.coins[ci];
              if (coin.x === x && coin.y === y && !coin.collectable) {
                coin.collectable = true;
                events.push({ type: "coinFound", agent: bomb.owner, x: x, y: y });
              }
            }
          }
        }
        state.explosions.push({
          coords: coords,
          owner: bomb.owner,
          timer: EXPLOSION_TIMER,
          stage: 0
        });
        events.push({
          type: "explosion",
          agent: bomb.owner,
          x: bomb.x,
          y: bomb.y
        });
        bomb.active = false;
      } else {
        bomb.timer -= 1;
        remaining.push(bomb);
      }
    }
    state.bombs = remaining;
  }

  function evaluateExplosions(state, events) {
    var hit = new Set();
    for (var e = 0; e < state.explosions.length; e += 1) {
      var explosion = state.explosions[e];
      if (explosion.stage !== 0) continue;
      var coordSet = new Set(
        explosion.coords.map(function (coord) {
          return keyOf(coord[0], coord[1]);
        })
      );
      var active = activeAgents(state);
      for (var a = 0; a < active.length; a += 1) {
        var agent = active[a];
        if (agent.dead) continue;
        if (!coordSet.has(keyOf(agent.x, agent.y))) continue;
        hit.add(agent.name);
        if (agent.name === explosion.owner) {
          agent.suicides += 1;
          events.push({ type: "suicide", agent: agent.name });
        } else {
          var owner = agentByName(state, explosion.owner);
          if (owner) {
            owner.score += 5;
            owner.kills += 1;
          }
          events.push({
            type: "kill",
            agent: explosion.owner,
            victim: agent.name
          });
        }
      }
    }
    hit.forEach(function (name) {
      var agent = agentByName(state, name);
      if (!agent) return;
      agent.dead = true;
      events.push({ type: "death", agent: name });
    });
  }

  function collectCoins(state, events) {
    for (var c = 0; c < state.coins.length; c += 1) {
      var coin = state.coins[c];
      if (!coin.collectable) continue;
      var active = activeAgents(state);
      for (var a = 0; a < active.length; a += 1) {
        var agent = active[a];
        if (agent.x === coin.x && agent.y === coin.y) {
          coin.collectable = false;
          agent.score += 1;
          agent.coins += 1;
          events.push({ type: "coin", agent: agent.name, x: coin.x, y: coin.y });
          break;
        }
      }
    }
  }

  function shouldStop(state) {
    if (state.step >= MAX_STEPS) return true;
    var active = activeAgents(state);
    if (active.length === 0) return true;
    if (
      active.length === 1 &&
      state.bombs.length === 0 &&
      state.explosions.length === 0
    ) {
      var crates = 0;
      for (var x = 0; x < COLS; x += 1) {
        for (var y = 0; y < ROWS; y += 1) {
          if (state.arena[x][y] === 1) crates += 1;
        }
      }
      var coinsLeft = state.coins.some(function (coin) {
        return coin.collectable;
      });
      return crates === 0 && !coinsLeft;
    }
    return false;
  }

  function stepWorld(state, order, actions) {
    if (state.over) return [];
    var events = [];

    state.step += 1;

    var active = activeAgents(state);
    active.forEach(function (agent) {
      agent.steps += 1;
    });

    for (var i = 0; i < order.length; i += 1) {
      var agent = agentByName(state, order[i]);
      if (!agent || agent.dead) continue;
      performAction(state, agent, actions[agent.name], events);
    }

    collectCoins(state, events);
    progressExplosions(state);
    updateBombs(state, events);
    evaluateExplosions(state, events);

    state.over = shouldStop(state);
    return events;
  }

  /* ----------------------------------------------------------
     Snapshot used by the rule-based bot
     ---------------------------------------------------------- */

  function snapshotFor(state, agent) {
    var explosionMap = [];
    for (var x = 0; x < COLS; x += 1) {
      explosionMap.push(new Array(ROWS).fill(0));
    }
    for (var e = 0; e < state.explosions.length; e += 1) {
      var explosion = state.explosions[e];
      if (explosion.stage !== 0) continue;
      for (var c = 0; c < explosion.coords.length; c += 1) {
        var coord = explosion.coords[c];
        explosionMap[coord[0]][coord[1]] = Math.max(
          explosionMap[coord[0]][coord[1]],
          explosion.timer - 1
        );
      }
    }

    var others = activeAgents(state)
      .filter(function (other) {
        return other.name !== agent.name;
      })
      .map(function (other) {
        return [other.name, other.score, other.bombsLeft, [other.x, other.y]];
      });

    return {
      arena: state.arena,
      field: state.arena,
      self: [agent.name, agent.score, agent.bombsLeft, [agent.x, agent.y]],
      others: others,
      bombs: state.bombs.map(function (bomb) {
        return [[bomb.x, bomb.y], bomb.timer];
      }),
      coins: state.coins
        .filter(function (coin) {
          return coin.collectable;
        })
        .map(function (coin) {
          return [coin.x, coin.y];
        }),
      explosionMap: explosionMap,
      explosion_map: explosionMap
    };
  }

  /* ----------------------------------------------------------
     Rule-based agent (faithful port of callbacks.py)
     ---------------------------------------------------------- */

  function samePoint(a, b) {
    return a[0] === b[0] && a[1] === b[1];
  }

  function minManhattan(targets, point) {
    var best = Infinity;
    for (var i = 0; i < targets.length; i += 1) {
      var d =
        Math.abs(targets[i][0] - point[0]) + Math.abs(targets[i][1] - point[1]);
      if (d < best) best = d;
    }
    return best;
  }

  function lookForTargets(freeSpace, start, targets, rng) {
    if (targets.length === 0) return null;

    var frontier = [start];
    var parent = new Map();
    var distance = new Map();
    parent.set(keyOf(start[0], start[1]), start);
    distance.set(keyOf(start[0], start[1]), 0);

    var best = start;
    var bestDistance = minManhattan(targets, start);

    while (frontier.length > 0) {
      var current = frontier.shift();
      var currentKey = keyOf(current[0], current[1]);
      var d = minManhattan(targets, current);
      if (d + distance.get(currentKey) <= bestDistance) {
        best = current;
        bestDistance = d + distance.get(currentKey);
      }
      if (d === 0) {
        best = current;
        break;
      }
      var x = current[0];
      var y = current[1];
      var neighbors = [
        [x + 1, y],
        [x - 1, y],
        [x, y + 1],
        [x, y - 1]
      ].filter(function (neighbor) {
        var nx = neighbor[0];
        var ny = neighbor[1];
        return (
          nx >= 0 &&
          nx < COLS &&
          ny >= 0 &&
          ny < ROWS &&
          freeSpace[nx][ny]
        );
      });
      shuffle(neighbors, rng);
      for (var n = 0; n < neighbors.length; n += 1) {
        var neighbor = neighbors[n];
        var neighborKey = keyOf(neighbor[0], neighbor[1]);
        if (!parent.has(neighborKey)) {
          frontier.push(neighbor);
          parent.set(neighborKey, current);
          distance.set(neighborKey, distance.get(currentKey) + 1);
        }
      }
    }

    var cursor = best;
    var guard = 0;
    while (guard < 600) {
      guard += 1;
      var cursorKey = keyOf(cursor[0], cursor[1]);
      var ancestor = parent.get(cursorKey);
      if (!ancestor || samePoint(ancestor, start)) return cursor;
      cursor = ancestor;
    }
    return start;
  }

  function RuleBot(name, seed) {
    this.name = name;
    this.rng = makeRng(seed || name);
    this.bombHistory = [];
    this.coordinateHistory = [];
    this.ignoreOthersTimer = 0;
  }

  RuleBot.prototype.reset = function () {
    this.bombHistory = [];
    this.coordinateHistory = [];
    this.ignoreOthersTimer = 0;
  };

  RuleBot.prototype.act = function (gameState) {
    var arena = gameState.arena;
    var self = gameState.self;
    var x = self[3][0];
    var y = self[3][1];
    var bombsLeft = self[2];
    var bombs = gameState.bombs;
    var bombXys = bombs.map(function (entry) {
      return entry[0];
    });
    var bombSet = new Set(
      bombXys.map(function (xy) {
        return keyOf(xy[0], xy[1]);
      })
    );
    var others = gameState.others.map(function (entry) {
      return entry[3];
    });
    var otherSet = new Set(
      others.map(function (xy) {
        return keyOf(xy[0], xy[1]);
      })
    );
    var coins = gameState.coins;

    var bombMap = [];
    var bombX;
    var bombY;
    for (bombX = 0; bombX < COLS; bombX += 1) {
      bombMap.push(new Array(ROWS).fill(5));
    }
    for (var b = 0; b < bombs.length; b += 1) {
      var bomb = bombs[b];
      var bx = bomb[0][0];
      var by = bomb[0][1];
      var timer = bomb[1];
      for (var h = -3; h <= 3; h += 1) {
        var ix = bx + h;
        var iy = by;
        if (ix > 0 && ix < COLS && iy > 0 && iy < ROWS) {
          bombMap[ix][iy] = Math.min(bombMap[ix][iy], timer);
        }
        ix = bx;
        iy = by + h;
        if (ix > 0 && ix < COLS && iy > 0 && iy < ROWS) {
          bombMap[ix][iy] = Math.min(bombMap[ix][iy], timer);
        }
      }
    }

    var repeatCount = this.coordinateHistory.filter(function (point) {
      return samePoint(point, [x, y]);
    }).length;
    if (repeatCount > 2) {
      this.ignoreOthersTimer = 5;
    } else {
      this.ignoreOthersTimer -= 1;
    }
    this.coordinateHistory.push([x, y]);
    if (this.coordinateHistory.length > 20) this.coordinateHistory.shift();

    var directions = [
      [x, y],
      [x + 1, y],
      [x - 1, y],
      [x, y + 1],
      [x, y - 1]
    ];
    var validTiles = [];
    for (var d = 0; d < directions.length; d += 1) {
      var tile = directions[d];
      var tx = tile[0];
      var ty = tile[1];
      var tileKey = keyOf(tx, ty);
      if (
        tx >= 0 &&
        tx < COLS &&
        ty >= 0 &&
        ty < ROWS &&
        arena[tx][ty] === 0 &&
        gameState.explosionMap[tx][ty] < 1 &&
        bombMap[tx][ty] > 0 &&
        !otherSet.has(tileKey) &&
        !bombSet.has(tileKey)
      ) {
        validTiles.push(tile);
      }
    }

    var validActions = new Set();
    if (validTiles.some(function (tile) { return tile[0] === x - 1 && tile[1] === y; })) validActions.add("LEFT");
    if (validTiles.some(function (tile) { return tile[0] === x + 1 && tile[1] === y; })) validActions.add("RIGHT");
    if (validTiles.some(function (tile) { return tile[0] === x && tile[1] === y - 1; })) validActions.add("UP");
    if (validTiles.some(function (tile) { return tile[0] === x && tile[1] === y + 1; })) validActions.add("DOWN");
    if (validTiles.some(function (tile) { return tile[0] === x && tile[1] === y; })) validActions.add("WAIT");
    if (bombsLeft && !this.bombHistory.some(function (point) { return samePoint(point, [x, y]); })) {
      validActions.add("BOMB");
    }

    var ideas = shuffle(["UP", "DOWN", "LEFT", "RIGHT"], this.rng);
    var cols = [];
    var rows = [];
    for (var i = 1; i < COLS - 1; i += 1) cols.push(i);
    for (var j = 1; j < ROWS - 1; j += 1) rows.push(j);

    var deadEnds = [];
    var crates = [];
    for (var cx = 0; cx < cols.length; cx += 1) {
      for (var cy = 0; cy < rows.length; cy += 1) {
        var gx = cols[cx];
        var gy = rows[cy];
        if (arena[gx][gy] === 1) {
          crates.push([gx, gy]);
        } else if (
          arena[gx][gy] === 0 &&
          [arena[gx + 1][gy], arena[gx - 1][gy], arena[gx][gy + 1], arena[gx][gy - 1]].filter(function (cell) {
            return cell === 0;
          }).length === 1
        ) {
          deadEnds.push([gx, gy]);
        }
      }
    }

    var targets = coins.concat(deadEnds, crates);
    if (this.ignoreOthersTimer <= 0 || crates.length + coins.length === 0) {
      targets = targets.concat(others);
    }
    targets = targets.filter(function (target) {
      return !bombSet.has(keyOf(target[0], target[1]));
    });

    var freeSpace = [];
    for (var fx = 0; fx < COLS; fx += 1) {
      var row = [];
      for (var fy = 0; fy < ROWS; fy += 1) row.push(arena[fx][fy] === 0);
      freeSpace.push(row);
    }
    if (this.ignoreOthersTimer > 0) {
      for (var oi = 0; oi < others.length; oi += 1) {
        freeSpace[others[oi][0]][others[oi][1]] = false;
      }
    }

    var target = lookForTargets(freeSpace, [x, y], targets, this.rng);
    if (target) {
      if (target[1] === y - 1) ideas.push("UP");
      if (target[1] === y + 1) ideas.push("DOWN");
      if (target[0] === x - 1) ideas.push("LEFT");
      if (target[0] === x + 1) ideas.push("RIGHT");
    } else {
      ideas.push("WAIT");
    }

    if (deadEnds.some(function (point) { return samePoint(point, [x, y]); })) {
      ideas.push("BOMB");
    }
    if (others.length > 0) {
      var nearest = Infinity;
      for (var oo = 0; oo < others.length; oo += 1) {
        var dist = Math.abs(others[oo][0] - x) + Math.abs(others[oo][1] - y);
        if (dist < nearest) nearest = dist;
      }
      if (nearest <= 1) ideas.push("BOMB");
    }
    if (
      target &&
      samePoint(target, [x, y]) &&
      [arena[x + 1][y], arena[x - 1][y], arena[x][y + 1], arena[x][y - 1]].filter(function (cell) {
        return cell === 1;
      }).length > 0
    ) {
      ideas.push("BOMB");
    }

    for (var bi = 0; bi < bombs.length; bi += 1) {
      var bombPos = bombs[bi][0];
      var bxx = bombPos[0];
      var byy = bombPos[1];
      if (bxx === x && Math.abs(byy - y) < 4) {
        if (byy > y) ideas.push("UP");
        if (byy < y) ideas.push("DOWN");
        ideas.push("LEFT");
        ideas.push("RIGHT");
      }
      if (byy === y && Math.abs(bxx - x) < 4) {
        if (bxx > x) ideas.push("LEFT");
        if (bxx < x) ideas.push("RIGHT");
        ideas.push("UP");
        ideas.push("DOWN");
      }
    }

    for (var sb = 0; sb < bombs.length; sb += 1) {
      if (bombs[sb][0][0] === x && bombs[sb][0][1] === y) {
        ideas = ideas.concat(ideas.slice(0, 4));
      }
    }

    while (ideas.length > 0) {
      var action = ideas.pop();
      if (validActions.has(action)) {
        if (action === "BOMB") {
          this.bombHistory.push([x, y]);
          if (this.bombHistory.length > 5) this.bombHistory.shift();
        }
        return action;
      }
    }
    return null;
  };

  /* ----------------------------------------------------------
     Canvas renderer
     ---------------------------------------------------------- */

  function Renderer(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.positions = new Map();
    this.scale = 1;
    this.resize();
    var self = this;
    if (global.ResizeObserver) {
      this.observer = new ResizeObserver(function () {
        self.resize();
      });
      this.observer.observe(canvas);
    } else {
      global.addEventListener("resize", function () {
        self.resize();
      });
    }
  }

  Renderer.prototype.resize = function () {
    var width = this.canvas.clientWidth || BOARD;
    var dpr = Math.min(global.devicePixelRatio || 1, 2);
    var pixels = Math.max(1, Math.round(width * dpr));
    if (this.canvas.width !== pixels) {
      this.canvas.width = pixels;
      this.canvas.height = pixels;
    }
    this.scale = pixels / BOARD;
  };

  Renderer.prototype.reset = function () {
    this.positions.clear();
  };

  Renderer.prototype.agentPosition = function (agent) {
    var position = this.positions.get(agent.name);
    if (!position) {
      position = { x: agent.x, y: agent.y };
      this.positions.set(agent.name, position);
    }
    var dx = agent.x - position.x;
    var dy = agent.y - position.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) {
      position.x = agent.x;
      position.y = agent.y;
    } else {
      position.x += dx * 0.26;
      position.y += dy * 0.26;
    }
    return position;
  };

  Renderer.prototype.draw = function (state, now) {
    var ctx = this.ctx;
    var scale = this.scale;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.imageSmoothingEnabled = false;

    ctx.fillStyle = "#050a0c";
    ctx.fillRect(0, 0, BOARD, BOARD);

    var x;
    var y;
    for (x = 0; x < COLS; x += 1) {
      for (y = 0; y < ROWS; y += 1) {
        ctx.fillStyle = (x + y) % 2 === 0 ? "#0a1518" : "#0b181c";
        ctx.fillRect(x * TILE, y * TILE, TILE, TILE);
      }
    }

    for (x = 0; x < COLS; x += 1) {
      for (y = 0; y < ROWS; y += 1) {
        var cell = state.arena[x][y];
        var px = x * TILE;
        var py = y * TILE;
        if (cell === -1) {
          if (images.wall) {
            ctx.globalAlpha = 0.66;
            ctx.drawImage(images.wall, px, py, TILE, TILE);
            ctx.globalAlpha = 1;
            ctx.fillStyle = "rgba(4, 12, 15, 0.5)";
            ctx.fillRect(px, py, TILE, TILE);
          } else {
            ctx.fillStyle = "#30282a";
            ctx.fillRect(px, py, TILE, TILE);
            ctx.strokeStyle = "rgba(151,199,196,.12)";
            ctx.strokeRect(px + 0.5, py + 0.5, TILE - 1, TILE - 1);
          }
        } else if (cell === 1) {
          if (images.crate) {
            ctx.globalAlpha = 0.9;
            ctx.drawImage(images.crate, px, py, TILE, TILE);
            ctx.globalAlpha = 1;
            ctx.fillStyle = "rgba(4, 12, 15, 0.22)";
            ctx.fillRect(px, py, TILE, TILE);
          } else {
            ctx.fillStyle = "#6a4a2c";
            ctx.fillRect(px + 1, py + 1, TILE - 2, TILE - 2);
          }
        } else {
          ctx.strokeStyle = "rgba(151, 199, 196, 0.045)";
          ctx.lineWidth = 1;
          ctx.strokeRect(px + 0.5, py + 0.5, TILE - 1, TILE - 1);
        }
      }
    }

    for (var c = 0; c < state.coins.length; c += 1) {
      var coin = state.coins[c];
      if (!coin.collectable) continue;
      var bob = Math.sin(now / 420 + coin.x * 1.7 + coin.y) * 1.6;
      ctx.save();
      ctx.shadowColor = "rgba(255, 210, 63, 0.55)";
      ctx.shadowBlur = 10;
      if (images.coin) {
        ctx.drawImage(
          images.coin,
          coin.x * TILE + 2,
          coin.y * TILE + 2 + bob,
          TILE - 4,
          TILE - 4
        );
      } else {
        ctx.fillStyle = "#ffd23f";
        ctx.beginPath();
        ctx.arc(coin.x * TILE + 15, coin.y * TILE + 15 + bob, 6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    for (var b = 0; b < state.bombs.length; b += 1) {
      var bomb = state.bombs[b];
      var owner = agentByName(state, bomb.owner);
      var color = owner ? owner.color : "yellow";
      var sprite = images["bomb-" + color] || images["bomb-yellow"];
      var pulse = 1 + Math.sin(now / 180 + b) * 0.045;
      var size = 27 * pulse;
      var bx = bomb.x * TILE + (TILE - size) / 2;
      var by = bomb.y * TILE + (TILE - size) / 2;
      if (sprite) {
        ctx.drawImage(sprite, bx, by, size, size);
      } else {
        ctx.fillStyle = "#16262a";
        ctx.beginPath();
        ctx.arc(bomb.x * TILE + 15, bomb.y * TILE + 15, 11, 0, Math.PI * 2);
        ctx.fill();
      }
      if (bomb.timer <= 1) {
        ctx.strokeStyle = "rgba(255, 97, 89, " + (0.32 + Math.sin(now / 90) * 0.18) + ")";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(bomb.x * TILE + 15, bomb.y * TILE + 15, 13, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    for (var ai = 0; ai < state.agents.length; ai += 1) {
      var agent = state.agents[ai];
      if (agent.dead) continue;
      var position = this.agentPosition(agent);
      var ax = position.x * TILE;
      var ay = position.y * TILE;
      var hop = Math.sin(now / 330 + ai * 1.4) * 1.2;
      var spriteKey = "robot-" + agent.color;
      var robot = images[spriteKey] || images["robot-blue"];

      ctx.save();
      ctx.fillStyle = "rgba(0, 0, 0, 0.34)";
      ctx.beginPath();
      ctx.ellipse(ax + 15, ay + 27, 9, 3.5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      if (agent.focus) {
        ctx.strokeStyle = "rgba(255, 210, 63, 0.75)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(ax + 1.5, ay + 1.5, TILE - 3, TILE - 3);
        ctx.fillStyle = "#ffd23f";
        ctx.beginPath();
        ctx.moveTo(ax + 15, ay - 3);
        ctx.lineTo(ax + 11, ay - 8);
        ctx.lineTo(ax + 19, ay - 8);
        ctx.closePath();
        ctx.fill();
      }

      if (robot) {
        ctx.drawImage(robot, ax + 1, ay + 1 + hop, TILE - 2, TILE - 2);
      } else {
        ctx.fillStyle = agent.color;
        ctx.fillRect(ax + 5, ay + 5, TILE - 10, TILE - 10);
      }
    }

    for (var e = 0; e < state.explosions.length; e += 1) {
      var explosion = state.explosions[e];
      var frame;
      if (explosion.stage === 0) {
        frame = explosion.timer > 1 ? images["explosion-1"] : images["explosion-0"];
      } else {
        frame = explosion.timer > 1 ? images["smoke-1"] : images["smoke-0"];
      }
      if (!frame) continue;
      var angle = explosion.stage === 0 ? ((now / 55) % 360) * (Math.PI / 180) : 0;
      ctx.save();
      ctx.globalAlpha = explosion.stage === 0 ? 1 : 0.55;
      for (var ec = 0; ec < explosion.coords.length; ec += 1) {
        var coord = explosion.coords[ec];
        var ex = coord[0] * TILE + TILE / 2;
        var ey = coord[1] * TILE + TILE / 2;
        ctx.save();
        ctx.translate(ex, ey);
        if (angle) ctx.rotate(angle * (ec % 2 === 0 ? 1 : -1));
        ctx.drawImage(frame, -TILE / 2, -TILE / 2, TILE, TILE);
        ctx.restore();
      }
      ctx.restore();
    }

    var shade = ctx.createRadialGradient(
      BOARD / 2,
      BOARD / 2,
      BOARD * 0.26,
      BOARD / 2,
      BOARD / 2,
      BOARD * 0.74
    );
    shade.addColorStop(0, "rgba(0,0,0,0)");
    shade.addColorStop(1, "rgba(0,0,0,0.26)");
    ctx.fillStyle = shade;
    ctx.fillRect(0, 0, BOARD, BOARD);
  };

  /* ----------------------------------------------------------
     Layouts
     ---------------------------------------------------------- */

  function layoutFromRecording(recording) {
    return {
      arena: recording.arena.map(function (row) {
        return row.slice();
      }),
      coins: recording.coins.map(function (coin) {
        return [coin[0], coin[1]];
      }),
      agents: recording.agents.map(function (agent) {
        return {
          name: agent.name,
          display: agent.display || agent.name,
          color: agent.color,
          start: [agent.start[0], agent.start[1]],
          human: false,
          focus: agent.name === recording.agent
        };
      })
    };
  }

  function layoutForBoard(board, selected) {
    var bots = [
      { name: "rule_based_agent_0", display: "Rule bot 01", color: "green" },
      { name: "rule_based_agent_1", display: "Rule bot 02", color: "yellow" },
      { name: "rule_based_agent_2", display: "Rule bot 03", color: "pink" }
    ];
    var agents = [
      {
        name: selected.name,
        display: selected.display,
        color: "blue",
        start: board.starts[0].slice(),
        human: false,
        focus: true
      }
    ];
    bots.forEach(function (bot, index) {
      agents.push({
        name: bot.name,
        display: bot.display,
        color: bot.color,
        start: board.starts[index + 1].slice(),
        human: false
      });
    });
    return {
      arena: board.arena.map(function (row) {
        return row.slice();
      }),
      coins: board.coins.map(function (coin) {
        return [coin[0], coin[1], !!coin[2]];
      }),
      agents: agents
    };
  }

  /* ----------------------------------------------------------
     Tournament session: one selected agent vs three rule bots
     ---------------------------------------------------------- */

  function TournamentSession(options) {
    this.canvas = options.canvas;
    this.boards = options.boards || [];
    this.selected = options.selected;
    this.totalRounds = options.rounds || 5;
    this.onUpdate = options.onUpdate || function () {};
    this.onRound = options.onRound || function () {};
    this.onEnd = options.onEnd || function () {};
    this.onEvents = options.onEvents || function () {};
    this.speed = options.speed || 1;
    this.stepMs = 105;
    this.renderer = new Renderer(this.canvas);
    this.rng = makeRng(hashSeed("tournament-" + this.selected.key + "-0"));
    this._acc = 0;
    this._last = performance.now();
    this._raf = null;
    this._loop = this._loop.bind(this);
    this.results = [];
    this.roundIndex = 0;
    this.finished = false;
    this.beginRound();
    this._raf = global.requestAnimationFrame(this._loop);
  }

  TournamentSession.prototype.beginRound = function () {
    var board = this.boards[this.roundIndex % this.boards.length];
    this.board = board;
    this.rng = makeRng(
      hashSeed("tournament-" + this.selected.key + "-" + board.seed + "-" + this.roundIndex)
    );
    this.state = createState(layoutForBoard(board, this.selected));
    this.renderer.reset();
    this.bots = {};
    var self = this;
    this.state.agents.forEach(function (agent) {
      if (agent.name === self.selected.name) {
        self.bots[agent.name] = self.makePolicy(agent.name);
      } else {
        self.bots[agent.name] = new RuleBot(
          agent.name,
          hashSeed(agent.name + "-" + board.seed + "-" + self.roundIndex)
        );
      }
    });
    this.roundEnded = false;
    this.playing = true;
    this._acc = 0;
    this._last = performance.now();
    this.onUpdate(this.state, this);
  };

  TournamentSession.prototype.makePolicy = function (name) {
    var models = global.BOMB_MODELS;
    var api = global.BombePolicy;
    if (this.selected.key === "hope" && api && models) {
      return new api.Policy(
        "hope",
        models.hope,
        makeRng(hashSeed(name + "-hope-" + this.board.seed + "-" + this.roundIndex))
      );
    }
    if (this.selected.key === "linear" && api && models) {
      return new api.Policy(
        "linear",
        models.linear,
        makeRng(hashSeed(name + "-linear-" + this.board.seed + "-" + this.roundIndex))
      );
    }
    return new RuleBot(
      name,
      hashSeed(name + "-rule-" + this.board.seed + "-" + this.roundIndex)
    );
  };

  TournamentSession.prototype.advance = function () {
    if (this.roundEnded) return;
    var state = this.state;
    if (state.over) {
      this.endRound();
      return;
    }

    var active = activeAgents(state);
    if (!active.length) {
      this.endRound();
      return;
    }

    var self = this;
    var actions = {};
    active.forEach(function (agent) {
      var bot = self.bots[agent.name];
      var action = bot ? bot.act(snapshotFor(state, agent)) : null;
      actions[agent.name] = action || "WAIT";
    });

    var order = shuffle(
      active.map(function (agent) {
        return agent.name;
      }),
      this.rng
    );
    var events = stepWorld(state, order, actions);
    this.onEvents(events, state, this);
    this.onUpdate(state, this);

    var focus = agentByName(state, this.selected.name);
    if (state.over || (focus && focus.dead)) this.endRound();
  };

  TournamentSession.prototype.endRound = function () {
    if (this.roundEnded) return;
    this.roundEnded = true;
    this.playing = false;

    var focus = agentByName(this.state, this.selected.name);
    var opponents = this.state.agents.filter(function (agent) {
      return agent.name !== this.selected.name;
    }, this);
    var bestOpponent = opponents.reduce(function (best, agent) {
      return Math.max(best, agent.score);
    }, 0);
    var result = {
      round: this.roundIndex + 1,
      seed: this.board.seed,
      score: focus ? focus.score : 0,
      coins: focus ? focus.coins : 0,
      kills: focus ? focus.kills : 0,
      suicides: focus ? focus.suicides : 0,
      steps: this.state.step,
      dead: focus ? focus.dead : true,
      won: focus ? focus.score >= bestOpponent : false
    };
    this.results.push(result);
    this.onRound(result, this.results, this);
    this.onUpdate(this.state, this);

    if (this.roundIndex + 1 >= this.totalRounds) {
      this.finishTournament();
      return;
    }

    var self = this;
    global.setTimeout(function () {
      if (self.finished) return;
      self.roundIndex += 1;
      self.beginRound();
    }, 1800);
  };

  TournamentSession.prototype.summary = function () {
    var results = this.results;
    var count = results.length || 1;
    function mean(key) {
      return (
        results.reduce(function (total, result) {
          return total + result[key];
        }, 0) / count
      );
    }
    return {
      rounds: results.length,
      results: results,
      totalScore: results.reduce(function (total, result) {
        return total + result.score;
      }, 0),
      totalCoins: results.reduce(function (total, result) {
        return total + result.coins;
      }, 0),
      meanScore: mean("score"),
      meanCoins: mean("coins"),
      meanKills: mean("kills"),
      meanSuicides: mean("suicides"),
      wins: results.filter(function (result) {
        return result.won;
      }).length
    };
  };

  TournamentSession.prototype.finishTournament = function () {
    if (this.finished) return;
    this.finished = true;
    this.playing = false;
    this.onUpdate(this.state, this);
    this.onEnd(this.summary(), this);
  };

  TournamentSession.prototype.pause = function () {
    this.playing = false;
    this.onUpdate(this.state, this);
  };

  TournamentSession.prototype.resume = function () {
    if (this.finished) return;
    this.playing = true;
    this._acc = 0;
    this._last = performance.now();
    this.onUpdate(this.state, this);
  };

  TournamentSession.prototype.setSpeed = function (speed) {
    this.speed = speed === 1 ? 1 : speed === 4 ? 4 : 2;
  };

  TournamentSession.prototype.stepDuration = function () {
    return this.stepMs / this.speed;
  };

  TournamentSession.prototype._loop = function (now) {
    var dt = Math.min(now - this._last, 160);
    this._last = now;
    if (this.playing) {
      this._acc += dt;
      var interval = this.stepDuration();
      var guard = 0;
      while (
        this._acc >= interval &&
        this.playing &&
        !this.roundEnded &&
        guard < 4
      ) {
        this._acc -= interval;
        guard += 1;
        this.advance();
      }
    }
    this.renderer.draw(this.state, now);
    this._raf = global.requestAnimationFrame(this._loop);
  };

  TournamentSession.prototype.destroy = function () {
    this.finished = true;
    if (this._raf) global.cancelAnimationFrame(this._raf);
    this._raf = null;
    if (this.renderer.observer) this.renderer.observer.disconnect();
  };

  /* ----------------------------------------------------------
     Sessions
     ---------------------------------------------------------- */

  function ArenaSession(options) {
    this.canvas = options.canvas;
    this.recording = options.recording;
    this.onUpdate = options.onUpdate || function () {};
    this.onEnd = options.onEnd || function () {};
    this.onEvents = options.onEvents || function () {};
    this.speed = 1;
    this.stepMs = 105;
    this.renderer = new Renderer(this.canvas);
    this.rng = makeRng(hashSeed("bomberle-replay-" + Date.now()));
    this._acc = 0;
    this._last = performance.now();
    this._raf = null;
    this._loop = this._loop.bind(this);
    this.reset();
    this._raf = global.requestAnimationFrame(this._loop);
  }

  ArenaSession.prototype.reset = function () {
    var layout = layoutFromRecording(this.recording);
    this.state = createState(layout);
    this.renderer.reset();
    this.bots = new Map();
    var self = this;
    this.state.agents.forEach(function (agent) {
      if (!agent.human) {
        self.bots.set(
          agent.name,
          new RuleBot(agent.name, hashSeed(agent.name + "-" + Math.random()))
        );
      }
    });
    this.playing = false;
    this.ended = false;
    this._acc = 0;
    this._last = performance.now();
    this.onUpdate(this.state, this);
  };

  ArenaSession.prototype.start = function () {
    if (this.ended) this.reset();
    this.playing = true;
    this._acc = 0;
    this._last = performance.now();
    this.onUpdate(this.state, this);
  };

  ArenaSession.prototype.pause = function () {
    this.playing = false;
    this.onUpdate(this.state, this);
  };

  ArenaSession.prototype.resume = function () {
    if (this.ended) {
      this.restart();
      return;
    }
    this.playing = true;
    this._acc = 0;
    this._last = performance.now();
    this.onUpdate(this.state, this);
  };

  ArenaSession.prototype.toggle = function () {
    if (this.playing) this.pause();
    else this.resume();
  };

  ArenaSession.prototype.restart = function () {
    this.reset();
    this.start();
  };

  ArenaSession.prototype.setSpeed = function (speed) {
    this.speed = speed === 2 ? 2 : 1;
  };

  ArenaSession.prototype.advance = function () {
    this.advanceWatch();
  };

  ArenaSession.prototype.advanceWatch = function () {
    var state = this.state;
    if (state.step >= this.recording.steps) {
      this.finish();
      return;
    }

    var index = state.step;
    var active = activeAgents(state).map(function (agent) {
      return agent.name;
    });
    var permutation =
      this.recording.permutations[index] ||
      active.map(function (_, position) {
        return position;
      });
    var order = permutation
      .map(function (position) {
        return active[position];
      })
      .filter(Boolean);

    var actions = {};
    active.forEach(function (name) {
      var recorded = this.recording.actions[name];
      var action = recorded && recorded[index] !== undefined ? recorded[index] : "WAIT";
      actions[name] = action === null ? "WAIT" : action;
    }, this);

    var events = stepWorld(state, order, actions);
    this.onEvents(events, state);

    if (state.over || state.step >= this.recording.steps) {
      this.finish();
      return;
    }
    this.onUpdate(state, this);
  };

  ArenaSession.prototype.finish = function () {
    if (this.ended) return;
    this.playing = false;
    this.ended = true;
    this.onUpdate(this.state, this);
    this.onEnd(this.state, this);
  };

  ArenaSession.prototype.stepDuration = function () {
    return this.stepMs / this.speed;
  };

  ArenaSession.prototype._loop = function (now) {
    var dt = Math.min(now - this._last, 160);
    this._last = now;
    if (this.playing) {
      this._acc += dt;
      var interval = this.stepDuration();
      var guard = 0;
      while (this._acc >= interval && this.playing && !this.ended && guard < 4) {
        this._acc -= interval;
        guard += 1;
        this.advance();
      }
    }
    this.renderer.draw(this.state, now);
    this._raf = global.requestAnimationFrame(this._loop);
  };

  ArenaSession.prototype.destroy = function () {
    if (this._raf) global.cancelAnimationFrame(this._raf);
    this._raf = null;
    if (this.renderer.observer) this.renderer.observer.disconnect();
  };

  global.BombeRLe = {
    loadAssets: loadAssets,
    createState: createState,
    ArenaSession: ArenaSession,
    TournamentSession: TournamentSession,
    Renderer: Renderer,
    layoutFromRecording: layoutFromRecording,
    layoutForBoard: layoutForBoard,
    activeAgents: activeAgents,
    actionOrder: ACTION_ORDER.slice(),
    MAX_STEPS: MAX_STEPS,
    hashSeed: hashSeed
  };
})(window);
