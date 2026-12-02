/*
 * Pure stroke logic (no Wii U APIs), so it can be unit-tested on a PC.
 * License: GPL-3.0-or-later
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace canvas {

    constexpr float LINE_WIDTH[3] = {4.0f, 10.0f, 24.0f};
    constexpr float ERASER_RADIUS[3] = {16.0f, 36.0f, 72.0f};

    struct Pt {
        int16_t x, y;
    };

    struct Stroke {
        uint8_t color = 0;
        uint8_t size = 0;
        std::vector<Pt> pts;
        int16_t minx = 0, miny = 0, maxx = 0, maxy = 0; // bounding box of the points

        void resetBox() {
            if (pts.empty()) {
                minx = miny = maxx = maxy = 0;
                return;
            }
            minx = maxx = pts[0].x;
            miny = maxy = pts[0].y;
            for (const auto &p : pts) growBox(p);
        }
        void growBox(const Pt &p) {
            if (p.x < minx) minx = p.x;
            if (p.x > maxx) maxx = p.x;
            if (p.y < miny) miny = p.y;
            if (p.y > maxy) maxy = p.y;
        }
        void add(const Pt &p) {
            if (pts.empty()) {
                minx = maxx = p.x;
                miny = maxy = p.y;
            } else {
                growBox(p);
            }
            pts.push_back(p);
        }
    };

    // Part of segment a->b inside the circle (c, R), as parameters t0..t1 in [0,1].
    inline bool circleSegment(float ax, float ay, float bx, float by, float cx, float cy, float R, float &t0, float &t1) {
        float dx = bx - ax, dy = by - ay;
        float fx = ax - cx, fy = ay - cy;
        float A = dx * dx + dy * dy;
        float C = fx * fx + fy * fy - R * R;
        if (A < 1e-6f) {
            if (C < 0.0f) {
                t0 = 0.0f;
                t1 = 1.0f;
                return true;
            }
            return false;
        }
        float B = 2.0f * (fx * dx + fy * dy);
        float disc = B * B - 4.0f * A * C;
        if (disc <= 0.0f) return false;
        float sq = std::sqrt(disc);
        float u0 = (-B - sq) / (2.0f * A);
        float u1 = (-B + sq) / (2.0f * A);
        if (u1 <= 0.0f || u0 >= 1.0f) return false;
        t0 = u0 < 0.0f ? 0.0f : u0;
        t1 = u1 > 1.0f ? 1.0f : u1;
        return true;
    }

    inline Pt lerpPt(const Pt &a, const Pt &b, float t) {
        return Pt{(int16_t) std::lround(a.x + (b.x - a.x) * t), (int16_t) std::lround(a.y + (b.y - a.y) * t)};
    }

    // Does the eraser circle (radius R around c) touch this stroke's path at all?
    inline bool strokeTouched(const Stroke &s, float cx, float cy, float R) {
        if (s.pts.empty()) return false;
        if (cx < s.minx - R || cx > s.maxx + R || cy < s.miny - R || cy > s.maxy + R) return false;
        if (s.pts.size() == 1) {
            float dx = s.pts[0].x - cx, dy = s.pts[0].y - cy;
            return dx * dx + dy * dy < R * R;
        }
        float t0, t1;
        for (size_t i = 0; i + 1 < s.pts.size(); i++) {
            if (circleSegment(s.pts[i].x, s.pts[i].y, s.pts[i + 1].x, s.pts[i + 1].y, cx, cy, R, t0, t1)) return true;
        }
        return false;
    }

    // Cut stroke s at the circle: the parts inside are dropped, the rest becomes new strokes.
    inline void clipStroke(const Stroke &s, float cx, float cy, float R, std::vector<Stroke> &pieces) {
        size_t n = s.pts.size();
        if (n < 2) return; // single dots that are touched simply disappear
        float R2 = R * R;
        auto inside = [&](const Pt &p) {
            float dx = p.x - cx, dy = p.y - cy;
            return dx * dx + dy * dy < R2;
        };
        Stroke piece;
        piece.color = s.color;
        piece.size = s.size;
        auto flush = [&]() {
            // drop empty or degenerate pieces (a single point, or all points identical)
            bool keep = piece.pts.size() >= 2 && (piece.minx != piece.maxx || piece.miny != piece.maxy);
            if (keep) {
                pieces.push_back(std::move(piece));
            }
            piece = Stroke();
            piece.color = s.color;
            piece.size = s.size;
        };
        if (!inside(s.pts[0])) piece.add(s.pts[0]);
        for (size_t i = 0; i + 1 < n; i++) {
            const Pt a = s.pts[i], b = s.pts[i + 1];
            float t0, t1;
            if (!circleSegment(a.x, a.y, b.x, b.y, cx, cy, R, t0, t1)) {
                if (piece.pts.empty()) piece.add(a);
                piece.add(b);
                continue;
            }
            if (t0 > 0.0f) {
                if (piece.pts.empty()) piece.add(a);
                piece.add(lerpPt(a, b, t0));
            }
            flush();
            if (t1 < 1.0f) {
                piece.add(lerpPt(a, b, t1));
                piece.add(b);
            }
        }
        flush();
    }

    // Erase everything inside the circle. Returns true when something changed.
    inline bool eraseCircle(std::vector<Stroke> &strokes, float cx, float cy, float baseRadius) {
        std::vector<size_t> hits;
        for (size_t i = 0; i < strokes.size(); i++) {
            float R = baseRadius + LINE_WIDTH[strokes[i].size] * 0.5f;
            if (strokeTouched(strokes[i], cx, cy, R)) hits.push_back(i);
        }
        if (hits.empty()) return false;
        std::vector<Stroke> out;
        out.reserve(strokes.size() + hits.size());
        size_t h = 0;
        for (size_t i = 0; i < strokes.size(); i++) {
            if (h < hits.size() && hits[h] == i) {
                h++;
                float R = baseRadius + LINE_WIDTH[strokes[i].size] * 0.5f;
                clipStroke(strokes[i], cx, cy, R, out);
            } else {
                out.push_back(std::move(strokes[i]));
            }
        }
        strokes = std::move(out);
        return true;
    }

} // namespace canvas
