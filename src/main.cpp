/*
 * DrawiiU - a drawing overlay plugin for the Wii U (Aroma / WUPS).
 *
 * Hold L + D-Pad Down + Right-Stick click on the GamePad to start/stop drawing mode.
 * While drawing mode is on, the GamePad's touch screen and buttons are hidden from the
 * running game and the touch screen draws on top of the game picture instead.
 *
 * The GX2 overlay technique (own context state + ColorShader, drawing into the color
 * buffer right before it is copied to the scan buffer) follows the NotificationModule
 * by Maschell/Dimok (GPL-3.0). The shader files in src/shaders/ come from there.
 *
 * License: GPL-3.0-or-later
 */

#include <wups.h>

#include <coreinit/cache.h>
#include <coreinit/debug.h>
#include <coreinit/mutex.h>
#include <gx2/context.h>
#include <gx2/display.h>
#include <gx2/draw.h>
#include <gx2/enum.h>
#include <gx2/mem.h>
#include <gx2/registers.h>
#include <gx2/state.h>
#include <gx2/surface.h>
#include <gx2/swap.h>
#include <memory/mappedmemory.h>
#include <vpad/input.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "canvas.h"
#include "shaders/ColorShader.h"

WUPS_PLUGIN_NAME("DrawiiU");
WUPS_PLUGIN_DESCRIPTION("Draw on the GamePad (and optionally the TV) on top of any game. L + D-Pad Down + R3 toggles drawing mode.");
WUPS_PLUGIN_VERSION("v0.2.0");
WUPS_PLUGIN_AUTHOR("katsperino");
WUPS_PLUGIN_LICENSE("GPL-3.0-or-later");

namespace {

    // ---------------------------------------------------------------------------------
    // Configuration
    // ---------------------------------------------------------------------------------

    constexpr uint32_t COMBO_MASK = VPAD_BUTTON_L | VPAD_BUTTON_DOWN | VPAD_BUTTON_STICK_R;

    // Everything is drawn in a virtual 1280x720 space that is stretched over each screen.
    constexpr float VW = 1280.0f;
    constexpr float VH = 720.0f;
    constexpr int BAR_Y = 628; // touches at or below this line hit the toolbar

    struct Rgb {
        uint8_t r, g, b;
    };

    constexpr int NUM_COLORS = 8;
    constexpr Rgb PALETTE[NUM_COLORS] = {
            {0, 0, 0},       // black
            {255, 255, 255}, // white
            {230, 40, 40},   // red
            {255, 150, 0},   // orange
            {255, 225, 0},   // yellow
            {40, 200, 70},   // green
            {40, 110, 240},  // blue
            {150, 70, 220},  // purple
    };

    using canvas::ERASER_RADIUS;
    using canvas::LINE_WIDTH;
    using canvas::Pt;
    using canvas::Stroke;

    constexpr int NUM_BUTTONS = 16;
    enum Button {
        BTN_COLOR0 = 0, // 0..7
        BTN_ERASER = 8,
        BTN_SIZE0 = 9, // 9..11
        BTN_TV = 12,
        BTN_UNDO = 13,
        BTN_CLEAR = 14,
        BTN_EXIT = 15,
    };

    constexpr Rgb COL_BAR = {28, 30, 36};
    constexpr Rgb COL_BTN = {58, 62, 72};
    constexpr Rgb COL_SEL = {80, 170, 255};
    constexpr Rgb COL_TVON = {40, 120, 70};
    constexpr Rgb COL_EXIT = {200, 50, 50};
    constexpr Rgb COL_WHITE = {245, 245, 245};

    constexpr int BTN_SIZE_PX = 64;
    constexpr int BTN_Y = 642;

    // small button in the top-left corner that hides/shows the toolbar
    constexpr int HIDE_X = 10;
    constexpr int HIDE_Y = 10;
    constexpr int HIDE_S = 64;

    int buttonX(int i) {
        int x = 16 + i * 72;
        if (i >= 8) x += 14;
        if (i >= 9) x += 14;
        if (i >= 12) x += 14;
        if (i >= 13) x += 14;
        return x;
    }

    // ---------------------------------------------------------------------------------
    // State shared between the input thread and the render thread
    // ---------------------------------------------------------------------------------

    OSMutex gMutex;
    bool gMutexInit = false;

    struct Lock {
        Lock() {
            OSLockMutex(&gMutex);
        }
        ~Lock() {
            OSUnlockMutex(&gMutex);
        }
    };

    std::vector<Stroke> gStrokes;
    std::vector<std::vector<Stroke>> gUndo;
    uint32_t gVertEstimate = 0;

    bool gEraser = false;
    bool gBarShown = true;
    int gColor = 2;
    int gSize = 1;

    std::atomic<bool> gActive{false};
    std::atomic<bool> gShow{false}; // keep showing the drawing after leaving drawing mode
    std::atomic<bool> gMirror{false};
    bool gDirty = true;

    // touch state
    bool sTouching = false;
    bool sInBar = false;
    bool sRing = false; // eraser cursor ring is shown
    int sLastX = 0, sLastY = 0;
    bool sComboPrev = false;
    bool sSuppress = false;

    // ---------------------------------------------------------------------------------
    // Geometry (triangles with per-vertex colors, rebuilt when something changed)
    // ---------------------------------------------------------------------------------

    constexpr int NUM_GEO = 4;
    constexpr uint32_t DISC_SEGMENTS = 8;
    constexpr uint32_t DISC_VERTS = DISC_SEGMENTS * 3;
    constexpr uint32_t TOOLBAR_RESERVE = 1500;

    struct GeoBuf {
        float *pos = nullptr;
        uint8_t *col = nullptr;  // plain colors
        uint8_t *colS = nullptr; // colors for sRGB scan buffers
    };

    GeoBuf gGeo[NUM_GEO];
    uint32_t gCap = 0;
    int gCur = -1;
    uint32_t gNS = 0; // vertices of strokes
    uint32_t gNT = 0; // vertices of toolbar (GamePad only)
    bool gGeoFailed = false;

    uint8_t gLin[256];
    bool gLinInit = false;
    float gCos[DISC_SEGMENTS + 1];
    float gSin[DISC_SEGMENTS + 1];
    constexpr int RING_SEGS = 48;
    float gRCos[RING_SEGS + 1];
    float gRSin[RING_SEGS + 1];
    float gTvScale = 1.0f, gTvOx = 0.0f, gTvOy = 0.0f; // TV drawing area: scale and offset (fraction of the screen)
    bool gTest = false; // calibration pattern (ZL while drawing)
    bool sZlPrev = false;

    void initLin() {
        if (gLinInit) return;
        for (uint32_t i = 0; i <= DISC_SEGMENTS; i++) {
            gCos[i] = std::cos((float) i * 6.2831853f / (float) DISC_SEGMENTS);
            gSin[i] = std::sin((float) i * 6.2831853f / (float) DISC_SEGMENTS);
        }
        for (int i = 0; i <= RING_SEGS; i++) {
            gRCos[i] = std::cos((float) i * 6.2831853f / (float) RING_SEGS);
            gRSin[i] = std::sin((float) i * 6.2831853f / (float) RING_SEGS);
        }
        for (int i = 0; i < 256; i++) {
            float c = i / 255.0f;
            float l = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            gLin[i] = (uint8_t) (l * 255.0f + 0.5f);
        }
        gLinInit = true;
    }

    struct Builder {
        float *p;
        uint8_t *c;
        uint8_t *cs;
        uint32_t n;
        uint32_t cap;

        void vert(float x, float y, Rgb col) {
            p[n * 3 + 0] = x * (2.0f / VW) - 1.0f;
            p[n * 3 + 1] = 1.0f - y * (2.0f / VH);
            p[n * 3 + 2] = 0.0f;
            c[n * 4 + 0] = col.r;
            c[n * 4 + 1] = col.g;
            c[n * 4 + 2] = col.b;
            c[n * 4 + 3] = 255;
            cs[n * 4 + 0] = gLin[col.r];
            cs[n * 4 + 1] = gLin[col.g];
            cs[n * 4 + 2] = gLin[col.b];
            cs[n * 4 + 3] = 255;
            n++;
        }
        void tri(float x0, float y0, float x1, float y1, float x2, float y2, Rgb col) {
            if (n + 3 > cap) return;
            vert(x0, y0, col);
            vert(x1, y1, col);
            vert(x2, y2, col);
        }
        void quad(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3, Rgb col) {
            tri(x0, y0, x1, y1, x2, y2, col);
            tri(x0, y0, x2, y2, x3, y3, col);
        }
        void rect(float x, float y, float w, float h, Rgb col) {
            quad(x, y, x + w, y, x + w, y + h, x, y + h, col);
        }
        void disc(float cx, float cy, float r, Rgb col) {
            for (uint32_t i = 0; i < DISC_SEGMENTS; i++) {
                tri(cx, cy, cx + gCos[i] * r, cy + gSin[i] * r, cx + gCos[i + 1] * r, cy + gSin[i + 1] * r, col);
            }
        }
        void line(float x0, float y0, float x1, float y1, float width, Rgb col) {
            float dx = x1 - x0, dy = y1 - y0;
            float len = std::sqrt(dx * dx + dy * dy);
            if (len < 0.001f) return;
            float nx = -dy / len * width * 0.5f;
            float ny = dx / len * width * 0.5f;
            quad(x0 + nx, y0 + ny, x1 + nx, y1 + ny, x1 - nx, y1 - ny, x0 - nx, y0 - ny, col);
        }
    };

    int barTop() {
        return gBarShown ? BAR_Y : 100000;
    }

    bool isThick(uint8_t size) {
        return LINE_WIDTH[size] >= 8.0f;
    }

    uint32_t costOf(size_t n, uint8_t size) {
        if (n == 0) return 0;
        uint32_t segs = (uint32_t) (n - 1) * 6;
        uint32_t discs = (n == 1) ? 1 : (isThick(size) ? (uint32_t) n : 2);
        return segs + discs * DISC_VERTS;
    }

    void recount() {
        gVertEstimate = 0;
        for (const auto &s : gStrokes) gVertEstimate += costOf(s.pts.size(), s.size);
    }

    void buildTest(Builder &b) {
        const Rgb red{255, 40, 40}, yel{255, 220, 0}, grn{40, 220, 60}, blu{60, 120, 255}, wht{255, 255, 255}, blk{0, 0, 0};
        // frame at the very edge of the 1280x720 canvas
        b.line(0, 3, VW, 3, 6, red);
        b.line(0, VH - 3, VW, VH - 3, 6, red);
        b.line(3, 0, 3, VH, 6, red);
        b.line(VW - 3, 0, VW - 3, VH, 6, red);
        // diagonals and centre cross
        b.line(0, 0, VW, VH, 2, yel);
        b.line(VW, 0, 0, VH, 2, yel);
        b.line(VW * 0.5f, 0, VW * 0.5f, VH, 3, wht);
        b.line(0, VH * 0.5f, VW, VH * 0.5f, 3, wht);
        // circle in the middle (should look round, 300 px across)
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < RING_SEGS; i++) {
                b.line(VW * 0.5f + gRCos[i] * 150, VH * 0.5f + gRSin[i] * 150,
                       VW * 0.5f + gRCos[i + 1] * 150, VH * 0.5f + gRSin[i + 1] * 150, pass == 0 ? 8.0f : 3.0f, pass == 0 ? blk : grn);
            }
        }
        // ticks every 10 % on all four edges, longer at 50 %
        for (int i = 1; i < 10; i++) {
            float len = (i == 5) ? 60.0f : 30.0f;
            float x = VW * (float) i / 10.0f, y = VH * (float) i / 10.0f;
            b.line(x, 0, x, len, 4, blu);
            b.line(x, VH, x, VH - len, 4, blu);
            b.line(0, y, len, y, 4, blu);
            b.line(VW, y, VW - len, y, 4, blu);
        }
        // corner markers: different colour per corner so you can tell which one is cut off
        b.disc(18, 18, 14, red);
        b.disc(VW - 18, 18, 14, grn);
        b.disc(18, VH - 18, 14, blu);
        b.disc(VW - 18, VH - 18, 14, yel);
    }

    void buildStrokes(Builder &b) {
        if (gTest) buildTest(b);
        for (const auto &s : gStrokes) {
            if (s.pts.empty()) continue;
            Rgb col = PALETTE[s.color];
            float w = LINE_WIDTH[s.size];
            size_t n = s.pts.size();
            bool thick = isThick(s.size);
            for (size_t i = 0; i < n; i++) {
                float x = s.pts[i].x, y = s.pts[i].y;
                if (n == 1 || thick || i == 0 || i == n - 1) b.disc(x, y, w * 0.5f, col);
                if (i > 0) b.line(s.pts[i - 1].x, s.pts[i - 1].y, x, y, w, col);
            }
        }
    }

    void buildButtons(Builder &b) {
        b.rect(0, (float) BAR_Y, VW, VH - (float) BAR_Y, COL_BAR);
        for (int i = 0; i < NUM_BUTTONS; i++) {
            float bx = (float) buttonX(i), by = (float) BTN_Y;
            float cx = bx + BTN_SIZE_PX * 0.5f, cy = by + BTN_SIZE_PX * 0.5f;
            bool selected = false;
            if (i <= 7) selected = !gEraser && gColor == i;
            else if (i == BTN_ERASER)
                selected = gEraser;
            else if (i >= BTN_SIZE0 && i < BTN_SIZE0 + 3)
                selected = gSize == i - BTN_SIZE0;
            if (selected) b.rect(bx - 4, by - 4, BTN_SIZE_PX + 8, BTN_SIZE_PX + 8, COL_SEL);
            Rgb bg = COL_BTN;
            if (i == BTN_TV && gMirror.load()) bg = COL_TVON;
            if (i == BTN_EXIT) bg = COL_EXIT;
            b.rect(bx, by, BTN_SIZE_PX, BTN_SIZE_PX, bg);

            if (i <= 7) {
                b.rect(bx + 6, by + 6, BTN_SIZE_PX - 12, BTN_SIZE_PX - 12, PALETTE[i]);
            } else if (i == BTN_ERASER) {
                b.line(cx - 14, cy + 10, cx + 14, cy - 10, 24, Rgb{240, 150, 170});
                b.line(cx - 14, cy + 10, cx - 6, cy + 4.5f, 24, COL_WHITE);
            } else if (i >= BTN_SIZE0 && i < BTN_SIZE0 + 3) {
                float r = LINE_WIDTH[i - BTN_SIZE0] * 0.5f + 2.0f;
                b.disc(cx, cy, r, COL_WHITE);
            } else if (i == BTN_TV) {
                b.rect(cx - 22, cy - 18, 44, 28, Rgb{210, 210, 215});
                b.rect(cx - 18, cy - 14, 36, 20, Rgb{25, 25, 30});
                b.rect(cx - 4, cy + 10, 8, 6, Rgb{210, 210, 215});
                b.rect(cx - 12, cy + 16, 24, 4, Rgb{210, 210, 215});
            } else if (i == BTN_UNDO) {
                b.tri(cx - 22, cy, cx - 2, cy - 17, cx - 2, cy + 17, COL_WHITE);
                b.rect(cx - 2, cy - 6, 22, 12, COL_WHITE);
            } else if (i == BTN_CLEAR) {
                b.rect(cx - 7, cy - 22, 14, 6, COL_WHITE);
                b.rect(cx - 18, cy - 16, 36, 6, COL_WHITE);
                b.rect(cx - 14, cy - 8, 28, 26, COL_WHITE);
                b.rect(cx - 6, cy - 4, 4, 18, COL_BTN);
                b.rect(cx + 2, cy - 4, 4, 18, COL_BTN);
            } else if (i == BTN_EXIT) {
                b.line(cx - 16, cy - 16, cx + 16, cy + 16, 8, COL_WHITE);
                b.line(cx + 16, cy - 16, cx - 16, cy + 16, 8, COL_WHITE);
            }
        }
    }

    void buildToolbar(Builder &b) {
        if (!gActive.load()) return; // outside drawing mode only the drawing itself stays visible
        if (gBarShown) buildButtons(b);

        // hide/show button (top-left): a little screen, with a bottom strip when the toolbar is visible
        float hx = (float) HIDE_X, hy = (float) HIDE_Y, hs = (float) HIDE_S;
        b.rect(hx - 2, hy - 2, hs + 4, hs + 4, Rgb{255, 255, 255});
        b.rect(hx, hy, hs, hs, COL_BAR);
        b.rect(hx + 14, hy + 16, 36, 32, COL_WHITE);
        b.rect(hx + 18, hy + 20, 28, 24, COL_BAR);
        if (gBarShown) b.rect(hx + 18, hy + 36, 28, 8, COL_WHITE);
        else
            b.rect(hx + 18, hy + 36, 28, 8, COL_BTN);

        // eraser cursor ring
        if (sRing && gEraser) {
            float r = ERASER_RADIUS[gSize];
            const uint32_t segs = DISC_SEGMENTS;
            for (int pass = 0; pass < 2; pass++) {
                Rgb col = pass == 0 ? Rgb{0, 0, 0} : COL_WHITE;
                float w = pass == 0 ? 6.0f : 2.5f;
                for (uint32_t i = 0; i < segs; i++) {
                    b.line((float) sLastX + gCos[i] * r, (float) sLastY + gSin[i] * r,
                           (float) sLastX + gCos[i + 1] * r, (float) sLastY + gSin[i + 1] * r, w, col);
                }
            }
        }
    }

    bool allocGeo() {
        if (gCap != 0) return true;
        if (gGeoFailed) return false;
        initLin();
        for (uint32_t cap = 150000; cap >= 15000; cap /= 2) {
            bool ok = true;
            GeoBuf tmp[NUM_GEO];
            for (int i = 0; i < NUM_GEO && ok; i++) {
                tmp[i].pos = (float *) MEMAllocFromMappedMemoryForGX2Ex(cap * 12, GX2_VERTEX_BUFFER_ALIGNMENT);
                tmp[i].col = (uint8_t *) MEMAllocFromMappedMemoryForGX2Ex(cap * 4, GX2_VERTEX_BUFFER_ALIGNMENT);
                tmp[i].colS = (uint8_t *) MEMAllocFromMappedMemoryForGX2Ex(cap * 4, GX2_VERTEX_BUFFER_ALIGNMENT);
                ok = tmp[i].pos && tmp[i].col && tmp[i].colS;
            }
            if (ok) {
                for (int i = 0; i < NUM_GEO; i++) gGeo[i] = tmp[i];
                gCap = cap;
                return true;
            }
            for (int i = 0; i < NUM_GEO; i++) {
                if (tmp[i].pos) MEMFreeToMappedMemory(tmp[i].pos);
                if (tmp[i].col) MEMFreeToMappedMemory(tmp[i].col);
                if (tmp[i].colS) MEMFreeToMappedMemory(tmp[i].colS);
            }
        }
        gGeoFailed = true;
        return false;
    }

    void freeGeo() {
        if (gCap == 0) return;
        for (int i = 0; i < NUM_GEO; i++) {
            MEMFreeToMappedMemory(gGeo[i].pos);
            MEMFreeToMappedMemory(gGeo[i].col);
            MEMFreeToMappedMemory(gGeo[i].colS);
            gGeo[i] = GeoBuf();
        }
        gCap = 0;
        gCur = -1;
    }

    // call with the lock held
    void rebuildGeometry() {
        int next = (gCur + 1) % NUM_GEO;
        GeoBuf &g = gGeo[next];
        Builder b{g.pos, g.col, g.colS, 0, gCap > TOOLBAR_RESERVE ? gCap - TOOLBAR_RESERVE : 0};
        buildStrokes(b);
        gNS = b.n;
        b.cap = gCap;
        buildToolbar(b);
        gNT = b.n - gNS;
        // keep triangles complete
        uint32_t total = b.n;
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, g.pos, total * 12);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, g.col, total * 4);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, g.colS, total * 4);
        gCur = next;
        gDirty = false;
    }

    // ---------------------------------------------------------------------------------
    // Drawing logic (touch input)
    // ---------------------------------------------------------------------------------

    void pushUndo() {
        if (gUndo.size() >= 10) gUndo.erase(gUndo.begin());
        for (;;) {
            size_t pts = gStrokes.size() * 8;
            for (const auto &u : gUndo) for (const auto &st : u) pts += st.pts.size() + 8;
            if (pts < 400000 || gUndo.empty()) break;
            gUndo.erase(gUndo.begin());
        }
        gUndo.push_back(gStrokes);
    }

    // Real eraser: cuts every stroke at the edge of the eraser circle (see canvas.h).
    int sEraseBudget = 0;
    void eraseAt(float cx, float cy) {
        if (sEraseBudget <= 0) return;
        sEraseBudget--;
        if (canvas::eraseCircle(gStrokes, cx, cy, ERASER_RADIUS[gSize])) {
            recount();
            gDirty = true;
        }
    }

    bool addPoint(Stroke &s, int x, int y) {
        uint32_t before = costOf(s.pts.size(), s.size);
        uint32_t after = costOf(s.pts.size() + 1, s.size);
        uint32_t limit = gCap > TOOLBAR_RESERVE ? gCap - TOOLBAR_RESERVE : 0;
        if (gVertEstimate + (after - before) > limit) return false;
        s.add(Pt{(int16_t) x, (int16_t) y});
        gVertEstimate += after - before;
        gDirty = true;
        return true;
    }

    void beginGesture(int x, int y) {
        pushUndo();
        sLastX = x;
        sLastY = y;
        if (gEraser) {
            sRing = true;
            gDirty = true;
            eraseAt((float) x, (float) y);
        } else {
            Stroke s;
            s.color = (uint8_t) gColor;
            s.size = (uint8_t) gSize;
            gStrokes.push_back(std::move(s));
            if (!addPoint(gStrokes.back(), x, y)) gStrokes.pop_back();
        }
    }

    void moveGesture(int x, int y) {
        if (gEraser) {
            float dx = (float) (x - sLastX), dy = (float) (y - sLastY);
            float dist = std::sqrt(dx * dx + dy * dy);
            float step = ERASER_RADIUS[gSize] * 0.5f;
            if (dist / step > 6.0f) step = dist / 6.0f; // bound the work per sample
            int steps = (int) (dist / step) + 1;
            for (int i = 1; i <= steps; i++) {
                eraseAt((float) sLastX + dx * i / steps, (float) sLastY + dy * i / steps);
            }
            sLastX = x;
            sLastY = y;
            gDirty = true;
        } else {
            if (gStrokes.empty()) return;
            float minDist = LINE_WIDTH[gSize] / 4.0f;
            if (minDist < 3.0f) minDist = 3.0f;
            float dx = (float) (x - sLastX), dy = (float) (y - sLastY);
            if (dx * dx + dy * dy < minDist * minDist) return;
            if (addPoint(gStrokes.back(), x, y)) {
                sLastX = x;
                sLastY = y;
            }
        }
    }

    void barPress(int x) {
        for (int i = 0; i < NUM_BUTTONS; i++) {
            int bx = buttonX(i);
            if (x < bx - 4 || x >= bx + BTN_SIZE_PX + 4) continue;
            if (i <= 7) {
                gColor = i;
                gEraser = false;
            } else if (i == BTN_ERASER) {
                gEraser = true;
            } else if (i >= BTN_SIZE0 && i < BTN_SIZE0 + 3) {
                gSize = i - BTN_SIZE0;
            } else if (i == BTN_TV) {
                gMirror.store(!gMirror.load());
            } else if (i == BTN_UNDO) {
                if (!gUndo.empty()) {
                    gStrokes = std::move(gUndo.back());
                    gUndo.pop_back();
                    recount();
                }
            } else if (i == BTN_CLEAR) {
                if (!gStrokes.empty()) {
                    pushUndo();
                    gStrokes.clear();
                    recount();
                }
            } else if (i == BTN_EXIT) {
                gActive.store(false);
                sSuppress = true;
            }
            gDirty = true;
            return;
        }
    }

    void handleTouch(bool touched, int x, int y) {
        if (!touched) {
            if (sRing) {
                sRing = false;
                gDirty = true;
            }
            sTouching = false;
            sInBar = false;
            return;
        }
        if (x < 0) x = 0;
        if (x > (int) VW - 1) x = (int) VW - 1;
        if (y < 0) y = 0;
        if (y > (int) VH - 1) y = (int) VH - 1;
        if (!sTouching) {
            sTouching = true;
            if (x < HIDE_X + HIDE_S + 8 && y < HIDE_Y + HIDE_S + 8) {
                sInBar = true;
                gBarShown = !gBarShown;
                gDirty = true;
            } else if (y >= barTop()) {
                sInBar = true;
                barPress(x);
            } else {
                sInBar = false;
                beginGesture(x, y);
            }
        } else if (!sInBar && y < barTop()) {
            moveGesture(x, y);
        }
    }

    void blankSample(VPADStatus &s) {
        const uint32_t keep = VPAD_BUTTON_HOME;
        s.hold &= keep;
        s.trigger &= keep;
        s.release &= keep;
        s.leftStick.x = 0.0f;
        s.leftStick.y = 0.0f;
        s.rightStick.x = 0.0f;
        s.rightStick.y = 0.0f;
        VPADTouchData *tps[3] = {&s.tpNormal, &s.tpFiltered1, &s.tpFiltered2};
        for (auto *tp : tps) {
            tp->touched = 0;
            tp->x = 0;
            tp->y = 0;
            tp->validity = 0;
        }
    }

    // ---------------------------------------------------------------------------------
    // GX2 state
    // ---------------------------------------------------------------------------------

    GX2ContextState *gCtx = nullptr;
    GX2ContextState *gOrigCtx = nullptr;
    GX2ColorBuffer gLastTV;
    GX2ColorBuffer gLastDRC;
    bool gHaveTV = false;
    bool gHaveDRC = false;
    GX2SurfaceFormat gTVFormat = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    GX2SurfaceFormat gDRCFormat = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    bool gGfxReady = false;
    bool gDrawnThisFrame[2] = {false, false}; // [0] = TV, [1] = DRC

    bool isTV(GX2ScanTarget t) {
        return (t & (GX2_SCAN_TARGET_TV0 | GX2_SCAN_TARGET_TV1)) != 0;
    }

    bool overlayWanted(GX2ScanTarget t) {
        if (!gActive.load() && !gShow.load()) return false;
        if (isTV(t) && !gMirror.load()) return false;
        return true;
    }

    // Returns true when geometry is ready to be drawn.
    bool prepareFrame() {
        if (!gGfxReady || !gCtx || !gOrigCtx) return false;
        Lock l;
        if (!allocGeo()) {
            gActive.store(false);
            return false;
        }
        if (gDirty || gCur < 0) rebuildGeometry();
        return gCur >= 0 && (gNS + gNT) > 0;
    }

} // namespace

// -------------------------------------------------------------------------------------
// Hooks
// -------------------------------------------------------------------------------------

DECL_FUNCTION(void, GX2GetCurrentScanBuffer, GX2ScanTarget scanTarget, GX2ColorBuffer *cb) {
    real_GX2GetCurrentScanBuffer(scanTarget, cb);
    if (cb) {
        if (isTV(scanTarget)) {
            memcpy(&gLastTV, cb, sizeof(GX2ColorBuffer));
            gHaveTV = true;
        } else {
            memcpy(&gLastDRC, cb, sizeof(GX2ColorBuffer));
            gHaveDRC = true;
        }
    }
}

DECL_FUNCTION(void, GX2SetContextState, GX2ContextState *state) {
    real_GX2SetContextState(state);
    gOrigCtx = state;
}

DECL_FUNCTION(void, GX2SetupContextStateEx, GX2ContextState *state, BOOL unk1) {
    real_GX2SetupContextStateEx(state, unk1);
    gOrigCtx = state;
}

DECL_FUNCTION(void, GX2SetTVBuffer, void *buffer, uint32_t size, int32_t mode, GX2SurfaceFormat format, GX2BufferingMode buffering) {
    gTVFormat = format;
    real_GX2SetTVBuffer(buffer, size, mode, format, buffering);
}

DECL_FUNCTION(void, GX2SetDRCBuffer, void *buffer, uint32_t size, uint32_t mode, GX2SurfaceFormat format, GX2BufferingMode buffering) {
    gDRCFormat = format;
    real_GX2SetDRCBuffer(buffer, size, mode, format, buffering);
}

static void drawOverlayInto(GX2ColorBuffer *cb, GX2ScanTarget target) {
    bool tv = isTV(target);
    uint32_t count = tv ? gNS : (gNS + gNT);
    if (count == 0 || gCur < 0) return;
    const GeoBuf &g = gGeo[gCur];
    bool srgb = ((tv ? gTVFormat : gDRCFormat) & 0x400) != 0;

    real_GX2SetContextState(gCtx);
    GX2SetDefaultState();

    GX2SetColorBuffer(cb, GX2_RENDER_TARGET_0);
    {
        float W = (float) cb->surface.width, H = (float) cb->surface.height;
        float sc = tv ? gTvScale : 1.0f;
        float ox = tv ? gTvOx : 0.0f, oy = tv ? gTvOy : 0.0f;
        float vw = W * sc, vh = H * sc;
        GX2SetViewport((W - vw) * 0.5f + ox * W, (H - vh) * 0.5f + oy * H, vw, vh, 0.0f, 1.0f);
    }
    GX2SetScissor(0, 0, cb->surface.width, cb->surface.height);

    GX2SetDepthOnlyControl(FALSE, FALSE, GX2_COMPARE_FUNC_NEVER);
    GX2SetAlphaTest(TRUE, GX2_COMPARE_FUNC_GREATER, 0.0f);
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 1, FALSE, TRUE);
    GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, FALSE, FALSE);

    ColorShader *shader = ColorShader::instance();
    shader->setShaders();
    uint32_t total = gNS + gNT;
    shader->setAttributeBuffer(srgb ? g.colS : g.col, g.pos, total);
    static const float zero4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    static const float scale4[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    static const float white4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    shader->setAngle(0.0f);
    shader->setOffset(zero4);
    shader->setScale(scale4);
    shader->setColorIntensity(white4);
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, count, 0, 1);
    GX2Flush();

    real_GX2SetContextState(gOrigCtx);
}

DECL_FUNCTION(void, GX2CopyColorBufferToScanBuffer, const GX2ColorBuffer *colorBuffer, GX2ScanTarget scanTarget) {
    if (colorBuffer && overlayWanted(scanTarget) && prepareFrame()) {
        GX2ColorBuffer copy = *colorBuffer;
        drawOverlayInto(&copy, scanTarget);
        gDrawnThisFrame[isTV(scanTarget) ? 0 : 1] = true;
        real_GX2CopyColorBufferToScanBuffer(&copy, scanTarget);
        return;
    }
    real_GX2CopyColorBufferToScanBuffer(colorBuffer, scanTarget);
}

DECL_FUNCTION(void, GX2MarkScanBufferCopied, GX2ScanTarget scanTarget) {
    bool tv = isTV(scanTarget);
    if (overlayWanted(scanTarget) && !gDrawnThisFrame[tv ? 0 : 1] && (tv ? gHaveTV : gHaveDRC) && prepareFrame()) {
        GX2ColorBuffer copy = tv ? gLastTV : gLastDRC;
        if (copy.surface.image) {
            drawOverlayInto(&copy, scanTarget);
            gDrawnThisFrame[tv ? 0 : 1] = true;
        }
    }
    real_GX2MarkScanBufferCopied(scanTarget);
}

DECL_FUNCTION(void, GX2SwapScanBuffers, void) {
    gDrawnThisFrame[0] = false;
    gDrawnThisFrame[1] = false;
    real_GX2SwapScanBuffers();
}

DECL_FUNCTION(void, GX2Init, uint32_t *attributes) {
    real_GX2Init(attributes);
    gGfxReady = false;
    if (!gCtx) {
        gCtx = (GX2ContextState *) MEMAllocFromMappedMemoryForGX2Ex(sizeof(GX2ContextState), GX2_CONTEXT_STATE_ALIGNMENT);
    }
    if (gCtx) {
        real_GX2SetupContextStateEx(gCtx, TRUE);
        DCInvalidateRange(gCtx, sizeof(GX2ContextState));
        if (ColorShader::instance()) gGfxReady = true;
    }
}

DECL_FUNCTION(int32_t, VPADRead, VPADChan chan, VPADStatus *buffers, uint32_t count, VPADReadError *outError) {
    int32_t result = real_VPADRead(chan, buffers, count, outError);
    if (result <= 0 || chan != VPAD_CHAN_0 || !buffers) return result;
    if (outError && *outError != VPAD_READ_SUCCESS) return result;

    // combo detection uses the newest sample
    uint32_t hold = buffers[0].hold;
    bool combo = (hold & COMBO_MASK) == COMBO_MASK;
    try {
        Lock l;
        sEraseBudget = 24;
        if (combo && !sComboPrev) {
            if (gActive.load()) {
                gActive.store(false);
                sSuppress = true;
                gDirty = true;
            } else if (gGfxReady) {
                gActive.store(true);
                gShow.store(true);
                sSuppress = true;
                gDirty = true;
            }
            sTouching = false;
            sInBar = false;
            sRing = false;
        }
        sComboPrev = combo;

        if (sSuppress && (hold & COMBO_MASK) == 0) sSuppress = false;
        bool zl = (hold & VPAD_BUTTON_ZL) != 0;
        if (zl && !sZlPrev && gActive.load()) {
            gTest = !gTest;
            gDirty = true;
        }
        sZlPrev = zl;
        if (gActive.load() && (hold & VPAD_BUTTON_ZR)) {
            // adjust the TV drawing area: D-pad moves, X bigger, Y smaller, A resets
            const float mv = 0.0015f, sz = 0.002f;
            if (hold & VPAD_BUTTON_LEFT) gTvOx -= mv;
            if (hold & VPAD_BUTTON_RIGHT) gTvOx += mv;
            if (hold & VPAD_BUTTON_UP) gTvOy -= mv;
            if (hold & VPAD_BUTTON_DOWN) gTvOy += mv;
            if (hold & VPAD_BUTTON_X) gTvScale += sz;
            if (hold & VPAD_BUTTON_Y) gTvScale -= sz;
            if (hold & VPAD_BUTTON_A) {
                gTvScale = 1.0f;
                gTvOx = gTvOy = 0.0f;
            }
            if (gTvScale < 0.5f) gTvScale = 0.5f;
            if (gTvScale > 1.5f) gTvScale = 1.5f;
            if (gTvOx < -0.5f) gTvOx = -0.5f;
            if (gTvOx > 0.5f) gTvOx = 0.5f;
            if (gTvOy < -0.5f) gTvOy = -0.5f;
            if (gTvOy > 0.5f) gTvOy = 0.5f;
        }
        bool active = gActive.load();
        if (!active && !sSuppress) return result;

        // samples are ordered newest -> oldest; draw from oldest to newest
        if (active) {
            for (int32_t i = result - 1; i >= 0; i--) {
                const VPADStatus &s = buffers[i];
                bool touched = s.tpNormal.touched != 0 && s.tpNormal.validity == 0;
                if (touched) {
                    VPADTouchData cal;
                    VPADGetTPCalibratedPointEx(chan, VPAD_TP_1280X720, &cal, &s.tpNormal);
                    handleTouch(true, cal.x, cal.y);
                } else {
                    handleTouch(false, 0, 0);
                }
            }
        }
        for (int32_t i = 0; i < result; i++) blankSample(buffers[i]);
    } catch (...) {
        // e.g. out of memory: leave drawing mode instead of taking the game down
        gActive.store(false);
        sTouching = false;
        sInBar = false;
        sRing = false;
    }
    return result;
}

WUPS_MUST_REPLACE(VPADRead, WUPS_LOADER_LIBRARY_VPAD, VPADRead);
WUPS_MUST_REPLACE(GX2GetCurrentScanBuffer, WUPS_LOADER_LIBRARY_GX2, GX2GetCurrentScanBuffer);
WUPS_MUST_REPLACE(GX2SetContextState, WUPS_LOADER_LIBRARY_GX2, GX2SetContextState);
WUPS_MUST_REPLACE(GX2SetupContextStateEx, WUPS_LOADER_LIBRARY_GX2, GX2SetupContextStateEx);
WUPS_MUST_REPLACE(GX2SetTVBuffer, WUPS_LOADER_LIBRARY_GX2, GX2SetTVBuffer);
WUPS_MUST_REPLACE(GX2SetDRCBuffer, WUPS_LOADER_LIBRARY_GX2, GX2SetDRCBuffer);
WUPS_MUST_REPLACE(GX2CopyColorBufferToScanBuffer, WUPS_LOADER_LIBRARY_GX2, GX2CopyColorBufferToScanBuffer);
WUPS_MUST_REPLACE(GX2MarkScanBufferCopied, WUPS_LOADER_LIBRARY_GX2, GX2MarkScanBufferCopied);
WUPS_MUST_REPLACE(GX2SwapScanBuffers, WUPS_LOADER_LIBRARY_GX2, GX2SwapScanBuffers);
WUPS_MUST_REPLACE(GX2Init, WUPS_LOADER_LIBRARY_GX2, GX2Init);

// -------------------------------------------------------------------------------------
// Plugin lifecycle
// -------------------------------------------------------------------------------------

INITIALIZE_PLUGIN() {
    if (!gMutexInit) {
        OSInitMutex(&gMutex);
        gMutexInit = true;
    }
}

DEINITIALIZE_PLUGIN() {
    gActive.store(false);
    Lock l;
    freeGeo();
    gStrokes.clear();
    gUndo.clear();
    if (gCtx) {
        MEMFreeToMappedMemory(gCtx);
        gCtx = nullptr;
    }
}

ON_APPLICATION_START() {
}

ON_APPLICATION_ENDS() {
    gActive.store(false);
    gShow.store(false);
    {
        Lock l;
        gStrokes.clear();
        gUndo.clear();
        gTest = false;
        gTvScale = 1.0f;
        gTvOx = gTvOy = 0.0f;
        gVertEstimate = 0;
        gDirty = true;
        sTouching = false;
        sInBar = false;
        sSuppress = false;
        sComboPrev = false;
    }
    gHaveTV = false;
    gHaveDRC = false;
    gGfxReady = false;
    gOrigCtx = nullptr;
    ColorShader::destroyInstance();
}
