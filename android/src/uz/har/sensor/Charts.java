package uz.har.sensor;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.view.View;

/** Ilovadagi diagrammalar: halqa, soatlik ustunlar, kun vaqt chizig'i, ulushli chiziq. */
final class Charts {
    private Charts() {}

    static Paint paint(int color) {
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setColor(color);
        return p;
    }

    /** Halqa diagramma: bugun har bir harakatga ketgan vaqt, markazda jami. */
    static class Donut extends View {
        double[] totals = new double[Ui.CLS.length];
        String center = "0 daq", sub = "kuzatildi";
        private final Paint arc = paint(0), track = paint(Ui.LINE), big = paint(Ui.INK), small = paint(Ui.MUTED);
        private final RectF r = new RectF();

        Donut(Context c) {
            super(c);
            arc.setStyle(Paint.Style.STROKE);
            arc.setStrokeCap(Paint.Cap.BUTT);
            track.setStyle(Paint.Style.STROKE);
            big.setTextAlign(Paint.Align.CENTER);
            big.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
            small.setTextAlign(Paint.Align.CENTER);
        }

        void set(double[] t, String c, String s) { totals = t; center = c; sub = s; invalidate(); }

        @Override protected void onDraw(Canvas cv) {
            float w = getWidth(), h = getHeight(), d = Math.min(w, h), sw = d * 0.13f;
            r.set((w - d) / 2 + sw / 2, (h - d) / 2 + sw / 2, (w + d) / 2 - sw / 2, (h + d) / 2 - sw / 2);
            arc.setStrokeWidth(sw);
            track.setStrokeWidth(sw);
            cv.drawArc(r, 0, 360, false, track);
            double sum = 0;
            for (double v : totals) sum += v;
            if (sum > 0) {
                float a = -90, gap = 1.6f;
                for (int i = 0; i < Ui.CLS.length; i++) {
                    float sweep = (float) (totals[i] / sum * 360);
                    if (sweep <= 0) continue;
                    arc.setColor(Ui.CLS[i]);
                    cv.drawArc(r, a + gap / 2, Math.max(0.5f, sweep - gap), false, arc);
                    a += sweep;
                }
            }
            big.setTextSize(d * 0.15f);
            small.setTextSize(d * 0.075f);
            cv.drawText(center, w / 2, h / 2 + d * 0.03f, big);
            cv.drawText(sub, w / 2, h / 2 + d * 0.14f, small);
        }
    }

    /** 24 soatlik ustunli diagramma: har soatda qaysi harakat qancha bo'lgan. */
    static class Hourly extends View {
        double[][] hourly = new double[24][Ui.CLS.length];
        int nowHour = -1;
        private final Paint bar = paint(0), grid = paint(Ui.LINE), label = paint(Ui.MUTED), now = paint(Ui.INK);
        private final RectF r = new RectF();

        Hourly(Context c) {
            super(c);
            grid.setStrokeWidth(Ui.dp(c, 1));
            label.setTextSize(Ui.dp(c, 10.5f));
            label.setTextAlign(Paint.Align.CENTER);
            now.setTextAlign(Paint.Align.CENTER);
            now.setTextSize(Ui.dp(c, 10.5f));
            now.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
        }

        void set(double[][] h, int nowH) { hourly = h; nowHour = nowH; invalidate(); }

        @Override protected void onDraw(Canvas cv) {
            float w = getWidth(), h = getHeight(), lab = Ui.dp(getContext(), 24), top = Ui.dp(getContext(), 4);
            float ch = h - lab - top, slot = w / 24f, bw = slot * 0.66f;
            double max = 60;  // kamida 1 daqiqa shkala
            for (double[] row : hourly) { double s = 0; for (double v : row) s += v; max = Math.max(max, s); }
            for (int k = 0; k <= 2; k++) {
                float y = top + ch * k / 2f;
                cv.drawLine(0, y, w, y, grid);
            }
            float rad = Ui.dp(getContext(), 2.5f);
            for (int hr = 0; hr < 24; hr++) {
                float x = hr * slot + (slot - bw) / 2, y = top + ch;
                double s = 0;
                for (double v : hourly[hr]) s += v;
                if (s <= 0) {
                    bar.setColor(Ui.LINE);
                    r.set(x, y - Ui.dp(getContext(), 2), x + bw, y);
                    cv.drawRoundRect(r, rad, rad, bar);
                }
                for (int c = 0; c < Ui.CLS.length; c++) {
                    if (hourly[hr][c] <= 0) continue;
                    float hh = (float) (hourly[hr][c] / max * ch);
                    bar.setColor(Ui.CLS[c]);
                    r.set(x, y - hh, x + bw, y);
                    cv.drawRect(r, bar);
                    y -= hh;
                }
            }
            for (int hr = 0; hr <= 24; hr += 6) {
                float x = Math.min(w - Ui.dp(getContext(), 8), Math.max(Ui.dp(getContext(), 8), hr * slot));
                cv.drawText(String.format("%02d", hr % 24 == 0 && hr == 24 ? 24 : hr), x, h - Ui.dp(getContext(), 3), label);
            }
            if (nowHour >= 0) {  // hozirgi soat: ustun ostida kichik nuqta (yozuvlarga tegmaydi)
                float x = nowHour * slot + slot / 2, y = top + ch + Ui.dp(getContext(), 5);
                cv.drawCircle(x, y, Ui.dp(getContext(), 2.2f), now);
            }
        }
    }

    /** Kun vaqt chizig'i 00:00–24:00: segmentlar sinf ranglarida, hozirgi vaqt belgisi. */
    static class Timeline extends View {
        double[][] segs = new double[0][];
        double nowS = -1;
        private final Paint seg = paint(0), track = paint(0xFFF0F0EC), label = paint(Ui.MUTED), now = paint(Ui.INK);
        private final RectF r = new RectF();

        Timeline(Context c) {
            super(c);
            label.setTextSize(Ui.dp(c, 10.5f));
            label.setTextAlign(Paint.Align.CENTER);
            now.setStrokeWidth(Ui.dp(c, 2));
        }

        void set(double[][] s, double n) { segs = s; nowS = n; invalidate(); }

        @Override protected void onDraw(Canvas cv) {
            float w = getWidth(), h = getHeight(), bh = h - Ui.dp(getContext(), 20), rad = Ui.dp(getContext(), 6);
            r.set(0, 0, w, bh);
            cv.drawRoundRect(r, rad, rad, track);
            for (double[] s : segs) {
                float x0 = (float) (s[0] / 86400 * w), x1 = (float) (s[1] / 86400 * w);
                seg.setColor(Ui.CLS[(int) s[2]]);
                r.set(x0, 0, Math.max(x0 + 1.5f, x1), bh);
                cv.drawRect(r, seg);
            }
            if (nowS >= 0) {
                float x = (float) (nowS / 86400 * w);
                cv.drawLine(x, -2, x, bh + 2, now);
            }
            String[] t = {"00", "06", "12", "18", "24"};
            for (int i = 0; i < 5; i++) {
                float x = Math.min(w - Ui.dp(getContext(), 8), Math.max(Ui.dp(getContext(), 8), w * i / 4f));
                cv.drawText(t[i], x, h - Ui.dp(getContext(), 3), label);
            }
        }
    }

    /** Ulushli gorizontal chiziq (kun qismi ichida harakatlar taqsimoti). */
    static class Stack extends View {
        double[] parts = new double[Ui.CLS.length];
        private final Paint p = paint(0), track = paint(Ui.LINE);
        private final RectF r = new RectF();

        Stack(Context c) { super(c); }

        void set(double[] v) { parts = v; invalidate(); }

        @Override protected void onDraw(Canvas cv) {
            float w = getWidth(), h = getHeight(), rad = h / 2;
            r.set(0, 0, w, h);
            cv.drawRoundRect(r, rad, rad, track);
            double sum = 0;
            for (double v : parts) sum += v;
            if (sum <= 0) return;
            cv.save();
            android.graphics.Path clip = new android.graphics.Path();
            clip.addRoundRect(r, rad, rad, android.graphics.Path.Direction.CW);
            cv.clipPath(clip);
            float x = 0;
            for (int i = 0; i < Ui.CLS.length; i++) {
                float ww = (float) (parts[i] / sum * w);
                if (ww <= 0) continue;
                p.setColor(Ui.CLS[i]);
                cv.drawRect(x, 0, x + ww, h, p);
                x += ww;
            }
            cv.restore();
        }
    }
}
