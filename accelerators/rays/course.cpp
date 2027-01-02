// A soft two-dimensional hint for the simulated local 3-D planner.
// Preserve the double arithmetic and (f,g,x,y,h) tie order of chart._path.
// No actions, height permissions, collision decisions or labels enter here.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <new>
#include <queue>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
constexpr int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
constexpr double diagonal = 0.70710678118654757;

// Decode bytes explicitly. No borrowed NumPy data pointer survives a call.
struct Grid {
    const char* cells;
    int width;
    int height;

    double read(int cell) const {
        double v;
        std::memcpy(&v, cells + sizeof(double) * cell, sizeof(v));
        return v;
    }

    int adjacent(int cell, int k) const {
        const int x = cell % width + dx[k], y = cell / width + dy[k];
        if (x < 0 || y < 0 || x >= width || y >= height) return -1;
        return y * width + x;
    }

    int order(int cell, int head) const {
        // Column-major index sorts in the same order as (x,y,heading).
        return ((cell % width) * height + cell / width) * 8 + head;
    }

    int index(int order) const {
        return (order / 8 % height) * width + (order / 8 / height);
    }
};

inline double edge(double a, double b, int k) {
    return (k % 2 ? diagonal : 0.5) * (a + b);
}

struct SearchItem {
    double f, g;
    int key;
    bool operator<(const SearchItem &r) const {
        if (f != r.f) return f > r.f;
        if (g != r.g) return g > r.g;
        return key > r.key;
    }
};

struct Records {
    double g[8];
    int parent[8];
    Records() {
        std::fill_n(g, 8, infinity);
        std::fill_n(parent, 8, -1);
    }
};

struct Stats {
    int settled = 0, expanded = 0, touched = 0;
    size_t reverse_heap = 0, heading_heap = 0;
    double price = 0.0;
};

std::vector<double> reverse(const Grid &grid, int end, Stats &log) {
    using Pair = std::pair<double, int>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> q;
    std::vector<double> value(grid.height * grid.width, infinity);
    value[end] = 0;
    q.push(Pair(0, end));
    while (!q.empty()) {
        log.reverse_heap = std::max(log.reverse_heap, q.size());
        Pair item = q.top();
        q.pop();
        const int i = item.second;
        if (item.first > value[i]) continue;
        log.settled++;
        const double unit = grid.read(i);
        for (int k = 0; k < 8; ++k) {
            const int j = grid.adjacent(i, k);
            if (j < 0) continue;
            const double cost = item.first + edge(unit, grid.read(j), k);
            if (cost < value[j]) {
                value[j] = cost;
                q.push(Pair(cost, j));
            }
        }
    }
    return value;
}

std::vector<std::int32_t> run(const Grid &grid, int start, int end, int head, double turn, Stats &log) {
    auto value = reverse(grid, end, log);
    double angle[8][8];
    for (int a = 0; a < 8; ++a) {
        for (int b = 0; b < 8; ++b) {
            int delta = (b + 12 - a) % 8 - 4;
            angle[a][b] = turn * (delta * delta);
        }
    }
    // Allocate headings only at touched sites. The reverse pass stores a
    // scalar per cell and no materialised 8-channel edge matrix.
    std::vector<int> site(value.size(), -1);
    std::deque<Records> nodes;
    std::priority_queue<SearchItem> q;
    const int first = grid.order(start, head);
    nodes.emplace_back();
    nodes[0].g[head] = 0;
    site[start] = 0;
    q.push({value[start], 0, first});
    while (!q.empty()) {
        log.heading_heap = std::max(log.heading_heap, q.size());
        const auto item = q.top();
        q.pop();
        const int h = item.key % 8;
        const int i = grid.index(item.key);
        if (item.g != nodes[site[i]].g[h]) continue;
        log.expanded++;
        if (i == end) {
            log.price = item.g;
            log.touched = static_cast<int>(nodes.size());
            std::vector<std::int32_t> rev;
            for (int key = item.key; key >= 0;) {
                const int cell = grid.index(key);
                rev.push_back(cell / grid.width);
                rev.push_back(cell % grid.width);
                key = nodes[site[cell]].parent[key % 8];
            }
            std::reverse(rev.begin(), rev.end());
            return rev;
        }
        const double unit = grid.read(i);
        for (int k = 0; k < 8; ++k) {
            const int j = grid.adjacent(i, k);
            if (j < 0) continue;
            const double g = item.g + edge(unit, grid.read(j), k) + angle[h][k];
            if (site[j] < 0) {
                site[j] = static_cast<int>(nodes.size());
                nodes.emplace_back();
            }
            auto &entry = nodes[site[j]];
            if (g < entry.g[k]) {
                entry.g[k] = g;
                entry.parent[k] = item.key;
                q.push({g + value[j], g, grid.order(j, k)});
            }
        }
    }
    return {};
}

PyObject *chain(PyObject *, PyObject *args) {
    const char *bytes = nullptr;
    Py_ssize_t length;
    int w, h, x, y, u, v, head;
    double turn;
    // A read-only bytes object ensures that the price field cannot change
    // even if later versions run the search outside the GIL.
    if (!PyArg_ParseTuple(args, "y#iiiiiiid:chain", &bytes, &length, &w, &h,
                          &x, &y, &u, &v, &head, &turn)) return nullptr;
    if (w <= 0 || h <= 0 || w > 512 || h > 512 ||
        length != Py_ssize_t(w * h * sizeof(double)) ||
        std::min(x, u) < 0 || std::max(x, u) >= w || std::min(y, v) < 0 ||
        std::max(y, v) >= h || head < 0 || head > 7 ||
        !std::isfinite(turn) || turn <= 0 || turn > 1.e9) {
        PyErr_SetString(PyExc_ValueError, "expected a bounded double grid, in-grid cells and a positive turn price");
        return nullptr;
    }
    const Grid grid{bytes, w, h};
    for (int i = 0; i < w * h; ++i) {
        const double cost = grid.read(i);
        if (!(cost > 0 && cost <= 1.e9)) {
            PyErr_SetString(PyExc_ValueError, "nonpositive or nonfinite course cost");
            return nullptr;
        }
    }
    try {
        Stats stats;
        auto path = run(grid, y*w+x, v*w+u, head, turn, stats);
        if (path.empty()) {
            PyErr_SetString(PyExc_RuntimeError, "missing path through finite weights");
            return nullptr;
        }
        return Py_BuildValue("(y#diiinn)", reinterpret_cast<const char*>(path.data()),
            static_cast<Py_ssize_t>(sizeof(std::int32_t) * path.size()),
            stats.price, stats.settled, stats.expanded, stats.touched,
            static_cast<Py_ssize_t>(stats.reverse_heap), static_cast<Py_ssize_t>(stats.heading_heap));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"chain", chain, METH_VARARGS, "Plan a heading-priced soft guide on a finite double grid."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_bevflight_course", nullptr, -1, methods};
}

PyMODINIT_FUNC PyInit__bevflight_course() { return PyModule_Create(&module); }
