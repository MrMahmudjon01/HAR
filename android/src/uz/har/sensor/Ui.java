package uz.har.sensor;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Calendar;

/**
 * Ilovaning yagona mavzusi: ranglar, o'lchamlar va umumiy elementlar.
 * Qiymatlar veb-dashboard (static/dashboard.html) bilan bir xil.
 */
final class Ui {
    private Ui() {}

    // Ranglar (dashboard.html :root bilan bir xil)
    static final int BG = 0xFFF6F5F1, CARD = 0xFFFFFFFF, INK = 0xFF1F2A24, MUTED = 0xFF6B746E, LINE = 0xFFE7E8E3;
    static final int GREEN = 0xFF2F7D5B, TERRA = 0xFFC2603A, SAGE = 0xFF9DB08A, SLATE = 0xFF5B6C8F;
    static final int OK_BG = 0xFFDDEBE3, BAD_BG = 0xFFF5E1D8;
    // Sinf ranglari: Yurish, Zinadan chiqish, Zinadan tushish, O‘tirish, Turish, Yotish
    // HarModel.ALL_CLASSES tartibida: yurish, yugurish, zina↑, zina↓, o‘tirish, turish, yotish, velosiped
    static final int[] CLS = {0xFF2F7D5B, 0xFF16867A, 0xFFC2603A, 0xFFD9A441, 0xFF5B6C8F, 0xFF9DB08A, 0xFF8C6A9E, 0xFF3D7FB8};
    static final String[] CLASSES = HarModel.ALL_CLASSES;

    static final int RADIUS = 14, PAD = 16, GAP = 12;

    static int dp(Context c, float v) {
        return Math.round(v * c.getResources().getDisplayMetrics().density);
    }

    static GradientDrawable round(int color, float radiusPx) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(radiusPx);
        return g;
    }

    /** Oq karta (radius 14, yengil soya). */
    static LinearLayout card(Context c) {
        LinearLayout l = new LinearLayout(c);
        l.setOrientation(LinearLayout.VERTICAL);
        l.setBackground(round(CARD, dp(c, RADIUS)));
        l.setElevation(dp(c, 1.5f));
        int p = dp(c, PAD);
        l.setPadding(p, p, p, p);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = dp(c, GAP);
        l.setLayoutParams(lp);
        return l;
    }

    /** Bo'lim sarlavhasi: KATTA HARF, 13, ikkilamchi rang (dashboard .card h2). */
    static TextView section(Context c, String s) {
        TextView t = text(c, s.toUpperCase(), 12.5f, MUTED, true);
        t.setLetterSpacing(0.06f);
        t.setPadding(0, 0, 0, dp(c, 10));
        return t;
    }

    static TextView text(Context c, String s, float sp, int color, boolean bold) {
        TextView t = new TextView(c);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        t.setTypeface(Typeface.create("sans-serif", bold ? Typeface.BOLD : Typeface.NORMAL));
        t.setIncludeFontPadding(false);
        return t;
    }

    static Button button(Context c, String s, int bg, int fg) {
        Button b = new Button(c);
        b.setText(s);
        b.setAllCaps(false);
        b.setTextColor(fg);
        b.setTextSize(15);
        b.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        b.setBackground(round(bg, dp(c, 12)));
        b.setStateListAnimator(null);
        return b;
    }

    /** Holat "pill"i (dashboard .pill). */
    static TextView pill(Context c) {
        TextView t = text(c, "", 12.5f, MUTED, true);
        int h = dp(c, 10), v = dp(c, 5);
        t.setPadding(h, v, h, v);
        t.setBackground(round(LINE, dp(c, 99)));
        return t;
    }

    static void setPill(TextView t, String s, boolean ok) {
        t.setText(s);
        t.setTextColor(ok ? GREEN : TERRA);
        ((GradientDrawable) t.getBackground()).setColor(ok ? OK_BG : BAD_BG);
    }

    static View dot(Context c, int color, int sizeDp) {
        View v = new View(c);
        GradientDrawable g = new GradientDrawable();
        g.setShape(GradientDrawable.OVAL);
        g.setColor(color);
        v.setBackground(g);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(c, sizeDp), dp(c, sizeDp));
        lp.gravity = Gravity.CENTER_VERTICAL;
        lp.rightMargin = dp(c, 8);
        v.setLayoutParams(lp);
        return v;
    }

    static LinearLayout row(Context c) {
        LinearLayout l = new LinearLayout(c);
        l.setOrientation(LinearLayout.HORIZONTAL);
        l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }

    /** Davomiylik: "45 s", "12 daq", "1 soat 5 daq". */
    static String dur(double s) {
        long x = Math.round(s);
        if (x < 60) return x + " s";
        long m = x / 60;
        if (m < 60) return m + " daq";
        return (m % 60 == 0) ? (m / 60) + " soat" : (m / 60) + " soat " + (m % 60) + " daq";
    }

    /** Qisqa davomiylik (ustunlar uchun): "45s", "12d", "1:05". */
    static String durShort(double s) {
        long x = Math.round(s);
        if (x < 60) return x + " s";
        long m = x / 60;
        if (m < 60) return m + " daq";
        return String.format("%d:%02d", m / 60, m % 60);
    }

    static String today() {
        String[] months = {"yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avgust",
                "sentabr", "oktabr", "noyabr", "dekabr"};
        String[] days = {"Yakshanba", "Dushanba", "Seshanba", "Chorshanba", "Payshanba", "Juma", "Shanba"};
        Calendar k = Calendar.getInstance();
        return days[k.get(Calendar.DAY_OF_WEEK) - 1] + ", " + k.get(Calendar.DAY_OF_MONTH) + "-" + months[k.get(Calendar.MONTH)];
    }

    static int alpha(int color, float a) {
        return Color.argb(Math.round(a * 255), Color.red(color), Color.green(color), Color.blue(color));
    }
}
