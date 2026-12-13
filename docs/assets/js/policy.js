/* ============================================================
   BombeRLe — browser policies for the real trained agents
   A faithful port of bbrl/features.py::v1_handcrafted and the
   NumPy HOPE (duelling Double DQN) / linear Q forward passes.
   ============================================================ */

(function (global) {
  "use strict";

  var COLS = 17;
  var ROWS = 17;
  var BOMB_TIMER = 4;
  var BOMB_POWER = 3;
  var SAFE = 99;
  var ACTIONS = ["UP", "RIGHT", "DOWN", "LEFT", "WAIT", "BOMB"];
  var MOVES = ["UP", "RIGHT", "DOWN", "LEFT"];
  var DELTAS = {
    UP: [0, -1],
    RIGHT: [1, 0],
    DOWN: [0, 1],
    LEFT: [-1, 0],
    WAIT: [0, 0],
    BOMB: [0, 0]
  };

  function key(x, y) {
    return x + "," + y;
  }

  function makeGrid(value) {
    var grid = [];
    for (var x = 0; x < COLS; x += 1) {
      grid.push(new Array(ROWS).fill(value));
    }
    return grid;
  }

  function blastCoords(field, x, y) {
    var out = [[x, y]];
    var dirs = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1]
    ];
    for (var d = 0; d < dirs.length; d += 1) {
      var dx = dirs[d][0];
      var dy = dirs[d][1];
      for (var i = 1; i <= BOMB_POWER; i += 1) {
        var nx = x + i * dx;
        var ny = y + i * dy;
        if (nx < 0 || nx >= COLS || ny < 0 || ny >= ROWS) break;
        if (field[nx][ny] === -1) break;
        out.push([nx, ny]);
      }
    }
    return out;
  }

  function dangerMap(gs) {
    var field = gs.field;
    var danger = makeGrid(SAFE);
    var bombs = gs.bombs || [];
    for (var b = 0; b < bombs.length; b += 1) {
      var bomb = bombs[b];
      var bx = bomb[0][0];
      var by = bomb[0][1];
      var timer = bomb[1];
      var coords = blastCoords(field, bx, by);
      for (var c = 0; c < coords.length; c += 1) {
        var x = coords[c][0];
        var y = coords[c][1];
        if (timer < danger[x][y]) danger[x][y] = timer;
      }
    }
    var explosion = gs.explosion_map;
    if (explosion) {
      for (var ex = 0; ex < COLS; ex += 1) {
        for (var ey = 0; ey < ROWS; ey += 1) {
          if (explosion[ex][ey] >= 1) danger[ex][ey] = 0;
        }
      }
    }
    return danger;
  }

  function freeMask(gs) {
    var field = gs.field;
    var mask = makeGrid(false);
    for (var x = 0; x < COLS; x += 1) {
      for (var y = 0; y < ROWS; y += 1) {
        mask[x][y] = field[x][y] === 0;
      }
    }
    var bombs = gs.bombs || [];
    for (var b = 0; b < bombs.length; b += 1) {
      mask[bombs[b][0][0]][bombs[b][0][1]] = false;
    }
    var others = gs.others || [];
    for (var o = 0; o < others.length; o += 1) {
      var pos = others[o][3];
      mask[pos[0]][pos[1]] = false;
    }
    return mask;
  }

  function lethalAt(danger, x, y, j) {
    if (x < 0 || x >= COLS || y < 0 || y >= ROWS) return true;
    var value = danger[x][y];
    return value === j || value === j - 1;
  }

  function escapeDirections(gs, extraBombAt) {
    var field = gs.field;
    var danger = dangerMap(gs);

    if (extraBombAt) {
      var blast = blastCoords(field, extraBombAt[0], extraBombAt[1]);
      for (var c = 0; c < blast.length; c += 1) {
        var bx = blast[c][0];
        var by = blast[c][1];
        if (BOMB_TIMER < danger[bx][by]) danger[bx][by] = BOMB_TIMER;
      }
    }

    var passable = freeMask(gs);
    if (extraBombAt) {
      passable[extraBombAt[0]][extraBombAt[1]] = false;
    }

    var self = gs.self[3];
    var ax = self[0];
    var ay = self[1];

    var maxDanger = -1;
    for (var mx = 0; mx < COLS; mx += 1) {
      for (var my = 0; my < ROWS; my += 1) {
        if (danger[mx][my] < SAFE && danger[mx][my] > maxDanger) {
          maxDanger = danger[mx][my];
        }
      }
    }
    if (maxDanger < 0) return [1, 1, 1, 1, 1];

    var horizon = BOMB_TIMER + 4;
    var limit = Math.min(horizon, maxDanger + 2);
    var out = [0, 0, 0, 0, 0];
    var firstMoves = MOVES.concat(["WAIT"]);

    for (var i = 0; i < firstMoves.length; i += 1) {
      var mv = firstMoves[i];
      var dx = DELTAS[mv][0];
      var dy = DELTAS[mv][1];
      var sx = ax + dx;
      var sy = ay + dy;
      if (mv !== "WAIT" && !passable[sx][sy]) continue;
      if (lethalAt(danger, sx, sy, 0)) continue;

      var seen = {};
      seen[key(sx, sy)] = true;
      var frontier = [[sx, sy]];
      var j = 1;
      var survived = false;

      while (frontier.length && j <= limit) {
        var next = [];
        for (var f = 0; f < frontier.length; f += 1) {
          var px = frontier[f][0];
          var py = frontier[f][1];
          for (var m = 0; m < firstMoves.length; m += 1) {
            var mv2 = firstMoves[m];
            var nx = px + DELTAS[mv2][0];
            var ny = py + DELTAS[mv2][1];
            if (mv2 !== "WAIT" && !passable[nx][ny]) continue;
            if (lethalAt(danger, nx, ny, j)) continue;
            var stateKey = key(nx, ny) + "," + j;
            if (seen[stateKey]) continue;
            seen[stateKey] = true;
            next.push([nx, ny]);
          }
        }
        if (!next.length) break;
        frontier = next;
        if (j >= limit) {
          survived = true;
          break;
        }
        j += 1;
      }
      if (survived || (frontier.length && j > limit)) out[i] = 1;
    }
    return out;
  }

  function bombImpact(gs, x, y) {
    var field = gs.field;
    var coords = blastCoords(field, x, y);
    var coordSet = {};
    for (var c = 0; c < coords.length; c += 1) {
      coordSet[key(coords[c][0], coords[c][1])] = true;
    }
    var crates = 0;
    var enemies = 0;
    for (var i = 0; i < coords.length; i += 1) {
      if (field[coords[i][0]][coords[i][1]] === 1) crates += 1;
    }
    var others = gs.others || [];
    for (var o = 0; o < others.length; o += 1) {
      var pos = others[o][3];
      if (coordSet[key(pos[0], pos[1])]) enemies += 1;
    }
    return [crates, enemies];
  }

  function featuresV1(gs) {
    var field = gs.field;
    var self = gs.self[3];
    var ax = self[0];
    var ay = self[1];
    var canBomb = gs.self[2];
    var coins = gs.coins || [];
    var others = (gs.others || []).map(function (entry) {
      return entry[3];
    });

    var out = new Array(25).fill(0);
    var i = 0;

    // 1-4: safe, reachable first moves (UP, RIGHT, DOWN, LEFT)
    var safeMoves = escapeDirections(gs);
    for (var s = 0; s < 4; s += 1) out[i + s] = safeMoves[s];
    i += 4;

    // 5: currently in danger
    var danger = dangerMap(gs);
    out[i] = danger[ax][ay] < SAFE ? 1 : 0;
    i += 1;

    // 6: may drop a bomb
    out[i] = canBomb ? 1 : 0;
    i += 1;

    // 7-8: nearest coin direction, normalised
    if (coins.length) {
      var nearestCoin = null;
      var bestCoin = Infinity;
      for (var ci = 0; ci < coins.length; ci += 1) {
        var cd =
          Math.abs(coins[ci][0] - ax) + Math.abs(coins[ci][1] - ay);
        if (cd < bestCoin) {
          bestCoin = cd;
          nearestCoin = coins[ci];
        }
      }
      var cdx = nearestCoin[0] - ax;
      var cdy = nearestCoin[1] - ay;
      var cnorm = Math.max(Math.abs(cdx), Math.abs(cdy), 1);
      out[i] = cdx / cnorm;
      out[i + 1] = cdy / cnorm;
    }
    i += 2;

    // 9-10: nearest crate direction, normalised
    var crate = null;
    var bestCrate = Infinity;
    for (var cx = 0; cx < COLS; cx += 1) {
      for (var cy = 0; cy < ROWS; cy += 1) {
        if (field[cx][cy] !== 1) continue;
        var crateDistance = Math.abs(cx - ax) + Math.abs(cy - ay);
        if (crateDistance < bestCrate) {
          bestCrate = crateDistance;
          crate = [cx, cy];
        }
      }
    }
    if (crate) {
      var rdx = crate[0] - ax;
      var rdy = crate[1] - ay;
      var rnorm = Math.max(Math.abs(rdx), Math.abs(rdy), 1);
      out[i] = rdx / rnorm;
      out[i + 1] = rdy / rnorm;
    }
    i += 2;

    // 11: recency placeholder; the agent patches this at act() time
    out[i] = 0;
    i += 1;

    // 12: is there a guaranteed escape if a bomb is placed here now?
    var withBomb = escapeDirections(gs, [ax, ay]);
    out[i] = withBomb[0] || withBomb[1] || withBomb[2] || withBomb[3] || withBomb[4] ? 1 : 0;
    i += 1;

    // 13-16: adjacent tiles are dangerous (UP, RIGHT, DOWN, LEFT)
    for (var m = 0; m < MOVES.length; m += 1) {
      var nx = ax + DELTAS[MOVES[m]][0];
      var ny = ay + DELTAS[MOVES[m]][1];
      if (nx >= 0 && nx < COLS && ny >= 0 && ny < ROWS) {
        out[i] = danger[nx][ny] < SAFE ? 1 : 0;
      } else {
        out[i] = 1;
      }
      i += 1;
    }

    // 17: bomb value (crate + 2 × opponent)
    var impact = bombImpact(gs, ax, ay);
    var potential = impact[0] + impact[1] * 2;
    out[i] = potential / 5;
    i += 1;

    // 18: wasted bomb flag
    out[i] = potential === 0 ? 1 : 0;
    i += 1;

    // 19: bias
    out[i] = 1;
    i += 1;

    // 20-23: plain walkability (UP, RIGHT, DOWN, LEFT)
    var passable = freeMask(gs);
    for (var w = 0; w < MOVES.length; w += 1) {
      var wx = ax + DELTAS[MOVES[w]][0];
      var wy = ay + DELTAS[MOVES[w]][1];
      var walkable =
        wx >= 0 && wx < COLS && wy >= 0 && wy < ROWS && passable[wx][wy];
      out[i] = walkable ? 1 : 0;
      i += 1;
    }

    // 24-25: nearest opponent direction, normalised
    if (others.length) {
      var nearestEnemy = null;
      var bestEnemy = Infinity;
      for (var oi = 0; oi < others.length; oi += 1) {
        var ed =
          Math.abs(others[oi][0] - ax) + Math.abs(others[oi][1] - ay);
        if (ed < bestEnemy) {
          bestEnemy = ed;
          nearestEnemy = others[oi];
        }
      }
      var edx = nearestEnemy[0] - ax;
      var edy = nearestEnemy[1] - ay;
      var enorm = Math.max(Math.abs(edx), Math.abs(edy), 1);
      out[i] = edx / enorm;
      out[i + 1] = edy / enorm;
    }

    return out;
  }

  function relu(value) {
    return value > 0 ? value : 0;
  }

  function hopeQ(features, model) {
    var p = model.params;
    var W1 = p[0];
    var b1 = p[1];
    var Wv1 = p[2];
    var bv1 = p[3];
    var Wv2 = p[4];
    var bv2 = p[5];
    var Wa1 = p[6];
    var ba1 = p[7];
    var Wa2 = p[8];
    var ba2 = p[9];

    var h = new Array(64);
    for (var i = 0; i < 64; i += 1) {
      var z = b1[i];
      for (var j = 0; j < 25; j += 1) z += features[j] * W1[j][i];
      h[i] = relu(z);
    }

    var hv = new Array(32);
    for (var v = 0; v < 32; v += 1) {
      var zv = bv1[v];
      for (var jv = 0; jv < 64; jv += 1) zv += h[jv] * Wv1[jv][v];
      hv[v] = relu(zv);
    }
    var value = bv2[0];
    for (var vv = 0; vv < 32; vv += 1) value += hv[vv] * Wv2[vv][0];

    var ha = new Array(32);
    for (var a = 0; a < 32; a += 1) {
      var za = ba1[a];
      for (var ja = 0; ja < 64; ja += 1) za += h[ja] * Wa1[ja][a];
      ha[a] = relu(za);
    }
    var adv = new Array(6);
    var mean = 0;
    for (var k = 0; k < 6; k += 1) {
      var qa = ba2[k];
      for (var ka = 0; ka < 32; ka += 1) qa += ha[ka] * Wa2[ka][k];
      adv[k] = qa;
      mean += qa;
    }
    mean /= 6;
    var q = new Array(6);
    for (var qq = 0; qq < 6; qq += 1) q[qq] = value + (adv[qq] - mean);
    return q;
  }

  function linearQ(features, model) {
    var W = model.W;
    var q = new Array(6);
    for (var a = 0; a < 6; a += 1) {
      var sum = 0;
      for (var i = 0; i < 25; i += 1) sum += W[a][i] * features[i];
      q[a] = sum;
    }
    return q;
  }

  function argmax(q, rng) {
    var best = -Infinity;
    var ties = [];
    for (var i = 0; i < q.length; i += 1) {
      if (q[i] > best) {
        best = q[i];
        ties = [i];
      } else if (q[i] === best) {
        ties.push(i);
      }
    }
    var pick = Math.floor(rng() * ties.length);
    if (pick >= ties.length) pick = ties.length - 1;
    return ties[pick];
  }

  function Policy(kind, model, rng) {
    this.kind = kind;
    this.model = model;
    this.rng = rng || Math.random;
    this.recent = [];
  }

  Policy.prototype.reset = function () {
    this.recent = [];
  };

  Policy.prototype.act = function (gs) {
    var features = featuresV1(gs);
    if (!features) return "WAIT";
    var ax = gs.self[3][0];
    var ay = gs.self[3][1];
    var seen = false;
    for (var i = 0; i < this.recent.length; i += 1) {
      if (this.recent[i][0] === ax && this.recent[i][1] === ay) {
        seen = true;
        break;
      }
    }
    features[10] = seen ? 1 : 0;
    this.recent.push([ax, ay]);
    if (this.recent.length > 4) this.recent.shift();

    var q =
      this.kind === "hope"
        ? hopeQ(features, this.model)
        : linearQ(features, this.model);
    return ACTIONS[argmax(q, this.rng)];
  };

  var api = {
    ACTIONS: ACTIONS,
    featuresV1: featuresV1,
    dangerMap: dangerMap,
    escapeDirections: escapeDirections,
    bombImpact: bombImpact,
    hopeQ: hopeQ,
    linearQ: linearQ,
    Policy: Policy
  };

  global.BombePolicy = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
