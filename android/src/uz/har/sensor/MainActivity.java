package uz.har.sensor;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.Locale;

/**
 * "Harakat" asosiy ekrani: hozirgi harakat, bugungi taqsimot, soatlar va kun qismlari,
 * vaqt chizig'i va xulosa. Hammasi telefonning o'zida hisoblanadi (DayLog), har 2 s da yangilanadi.
 */
public class MainActivity extends Activity {
    private final Handler h = new Handler(Looper.getMainLooper());
    private volatile boolean visible = false;

    private TextView conn, nowLabel, nowAct, nowSub, calibMsg, tracked, insights, footer;
    private Button startBtn, recBtn;
    private final Button[] chips = new Button[DayLog.N];
    private TextView recMsg, recCounts;
    private int selCls = 6;   // standart: Yotish
    private final TextView[] tileVal = new TextView[4], legVal = new TextView[DayLog.N], legPct = new TextView[DayLog.N];
    private final TextView[] partDom = new TextView[4], partTime = new TextView[4];
    private final Charts.Stack[] partBar = new Charts.Stack[4];
    private Charts.Donut donut;
    private Charts.Hourly hourly;
    private Charts.Timeline timeline;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        if (Build.VERSION.SDK_INT >= 33) requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 1);
        getWindow().setStatusBarColor(Ui.BG);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int p = dp(16);
        root.setPadding(p, dp(12), p, dp(28));

        root.addView(header());
        root.addView(nowCard());
        root.addView(trainCard());
        root.addView(tiles());
        root.addView(distributionCard());
        root.addView(hourlyCard());
        root.addView(partsCard());
        root.addView(timelineCard());
        root.addView(insightsCard());
        root.addView(settingsCard());

        ScrollView sv = new ScrollView(this);
        sv.setBackgroundColor(Ui.BG);
        sv.setFillViewport(true);
        sv.addView(root);
        // Android 15+: ilova status bar ostidan boshlanadi – yuqoridan joy qoldiramiz
        sv.setOnApplyWindowInsetsListener((v, ins) -> {
            int top = Build.VERSION.SDK_INT >= 30 ? ins.getInsets(WindowInsets.Type.systemBars()).top : ins.getSystemWindowInsetTop();
            int bot = Build.VERSION.SDK_INT >= 30 ? ins.getInsets(WindowInsets.Type.systemBars()).bottom : ins.getSystemWindowInsetBottom();
            root.setPadding(p, top + dp(12), p, bot + dp(28));
            return ins;
        });
        setContentView(sv);
        handleIntent(getIntent());
    }

    // ---------- bo'limlar ----------

    private View header() {
        LinearLayout row = Ui.row(this);
        LinearLayout left = new LinearLayout(this);
        left.setOrientation(LinearLayout.VERTICAL);
        left.addView(Ui.text(this, "Harakat", 28, Ui.INK, true));
        TextView date = Ui.text(this, Ui.today(), 14, Ui.MUTED, false);
        date.setPadding(0, dp(4), 0, 0);
        left.addView(date);
        row.addView(left, new LinearLayout.LayoutParams(0, -2, 1));
        conn = Ui.pill(this);
        row.addView(conn);
        row.setPadding(dp(2), 0, dp(2), dp(4));
        return row;
    }

    private View nowCard() {
        LinearLayout c = Ui.card(this);
        nowLabel = Ui.section(this, "Hozir");
        c.addView(nowLabel);
        nowAct = Ui.text(this, "—", 40, Ui.MUTED, true);
        c.addView(nowAct);
        nowSub = Ui.text(this, "Kuzatish boshlanmagan", 14, Ui.MUTED, false);
        nowSub.setPadding(0, dp(6), 0, dp(14));
        c.addView(nowSub);

        LinearLayout btns = Ui.row(this);
        startBtn = Ui.button(this, "Boshlash", Ui.GREEN, Color.WHITE);
        startBtn.setOnClickListener(v -> send(SensorService.running ? SensorService.ACTION_STOP : SensorService.ACTION_START));
        Button cal = Ui.button(this, "Kalibrlash", Ui.LINE, Ui.INK);
        cal.setOnClickListener(v -> send(SensorService.ACTION_CALIBRATE));
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, dp(48), 1.3f);
        LinearLayout.LayoutParams l2 = new LinearLayout.LayoutParams(0, dp(48), 1);
        l2.leftMargin = dp(10);
        btns.addView(startBtn, l1);
        btns.addView(cal, l2);
        c.addView(btns);
        calibMsg = Ui.text(this, "", 13, Ui.TERRA, false);
        calibMsg.setPadding(0, dp(8), 0, 0);
        c.addView(calibMsg);
        return c;
    }

    /** O'rgatish: foydalanuvchi o'z namunalarini yozib oladi (Personal). */
    private View trainCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "O‘rgatish (shaxsiy namunalar)"));
        TextView help = Ui.text(this, "Model noto‘g‘ri tanisa, o‘zingizni o‘rgating: harakatni tanlang va «Yozib olish»ni bosing. "
                + "5 soniya ichida o‘sha holatga o‘ting – telefon titraganda 60 soniya yoziladi, tugaganda yana titraydi. "
                + "Telefonni odatdagi joyida tuting va avval kalibrlang.", 13, Ui.MUTED, false);
        help.setLineSpacing(dp(2), 1f);
        help.setPadding(0, 0, 0, dp(10));
        c.addView(help);
        for (int r = 0; r < 2; r++) {
            LinearLayout row = Ui.row(this);
            for (int k = 0; k < 4; k++) {
                final int i = r * 4 + k;
                Button b = Ui.button(this, Ui.CLASSES[i], Ui.LINE, Ui.INK);
                b.setTextSize(12);
                b.setPadding(dp(2), 0, dp(2), 0);
                b.setSingleLine(true);
                b.setEllipsize(android.text.TextUtils.TruncateAt.END);
                b.setOnClickListener(v -> { selCls = i; paintChips(); });
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(40), 1);
                if (k > 0) lp.leftMargin = dp(6);
                lp.topMargin = dp(6);
                row.addView(b, lp);
                chips[i] = b;
            }
            c.addView(row);
        }
        LinearLayout btns = Ui.row(this);
        btns.setPadding(0, dp(12), 0, 0);
        recBtn = Ui.button(this, "Yozib olish (60 s)", Ui.GREEN, Color.WHITE);
        recBtn.setOnClickListener(v -> {
            Intent i = new Intent(this, SensorService.class).setAction(SensorService.ACTION_RECORD).putExtra("cls", selCls);
            startForegroundService(i);
        });
        Button clr = Ui.button(this, "Tozalash", Ui.LINE, Ui.INK);
        clr.setOnClickListener(v -> new android.app.AlertDialog.Builder(this)
                .setMessage("Barcha shaxsiy namunalar o‘chirilsinmi?")
                .setPositiveButton("O‘chirish", (dl, w) -> send(SensorService.ACTION_CLEAR))
                .setNegativeButton("Bekor qilish", null).show());
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, dp(46), 1.6f);
        LinearLayout.LayoutParams l2 = new LinearLayout.LayoutParams(0, dp(46), 1);
        l2.leftMargin = dp(10);
        btns.addView(recBtn, l1);
        btns.addView(clr, l2);
        c.addView(btns);
        recMsg = Ui.text(this, "", 13, Ui.TERRA, false);
        recMsg.setPadding(0, dp(8), 0, 0);
        c.addView(recMsg);
        recCounts = Ui.text(this, "", 12.5f, Ui.MUTED, false);
        recCounts.setPadding(0, dp(6), 0, 0);
        c.addView(recCounts);
        paintChips();
        return c;
    }

    private void paintChips() {
        for (int i = 0; i < chips.length; i++) {
            boolean on = i == selCls;
            ((android.graphics.drawable.GradientDrawable) chips[i].getBackground()).setColor(on ? Ui.CLS[i] : Ui.LINE);
            chips[i].setTextColor(on ? Color.WHITE : Ui.INK);
        }
    }

    private View tiles() {
        String[] names = {"Faol harakat", "O‘tirish", "Turish", "Yotish"};
        int[] colors = {Ui.CLS[0], Ui.CLS[4], Ui.CLS[5], Ui.CLS[6]};
        LinearLayout grid = new LinearLayout(this);
        grid.setOrientation(LinearLayout.VERTICAL);
        for (int r = 0; r < 2; r++) {
            LinearLayout row = Ui.row(this);
            for (int k = 0; k < 2; k++) {
                int i = r * 2 + k;
                LinearLayout t = Ui.card(this);
                LinearLayout head = Ui.row(this);
                head.addView(Ui.dot(this, colors[i], 9));
                head.addView(Ui.text(this, names[i], 13, Ui.MUTED, false));
                t.addView(head);
                tileVal[i] = Ui.text(this, "0 s", 22, Ui.INK, true);
                tileVal[i].setPadding(0, dp(8), 0, 0);
                t.addView(tileVal[i]);
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, -2, 1);
                lp.topMargin = dp(Ui.GAP);
                if (k == 1) lp.leftMargin = dp(Ui.GAP);
                row.addView(t, lp);
            }
            row.setClipToPadding(false);
            row.setPadding(0, 0, 0, dp(2));   // soya kesilmasligi uchun
            grid.addView(row);
        }
        return grid;
    }

    private View distributionCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "Bugungi taqsimot"));
        LinearLayout row = Ui.row(this);
        donut = new Charts.Donut(this);
        row.addView(donut, new LinearLayout.LayoutParams(dp(118), dp(118)));
        LinearLayout leg = new LinearLayout(this);
        leg.setOrientation(LinearLayout.VERTICAL);
        leg.setPadding(dp(14), 0, 0, 0);
        for (int i = 0; i < DayLog.N; i++) {
            LinearLayout r = Ui.row(this);
            r.setPadding(0, dp(4), 0, dp(4));
            r.addView(Ui.dot(this, Ui.CLS[i], 9));
            TextView n = Ui.text(this, Ui.CLASSES[i], 13.5f, Ui.INK, false);
            n.setSingleLine(true);
            n.setEllipsize(android.text.TextUtils.TruncateAt.END);
            r.addView(n, new LinearLayout.LayoutParams(0, -2, 1));
            legVal[i] = Ui.text(this, "0 s", 13.5f, Ui.INK, true);
            LinearLayout.LayoutParams vl = new LinearLayout.LayoutParams(-2, -2);
            vl.leftMargin = dp(8);
            r.addView(legVal[i], vl);
            legPct[i] = Ui.text(this, "", 12, Ui.MUTED, false);
            legPct[i].setGravity(Gravity.END);
            r.addView(legPct[i], new LinearLayout.LayoutParams(dp(40), -2));
            leg.addView(r);
        }
        row.addView(leg, new LinearLayout.LayoutParams(0, -2, 1));
        c.addView(row);
        tracked = Ui.text(this, "", 12.5f, Ui.MUTED, false);
        tracked.setPadding(0, dp(12), 0, 0);
        c.addView(tracked);
        return c;
    }

    private View hourlyCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "Kun davomida (soatlar bo‘yicha)"));
        hourly = new Charts.Hourly(this);
        c.addView(hourly, new LinearLayout.LayoutParams(-1, dp(150)));
        return c;
    }

    private View partsCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "Kun qismlari"));
        String[][] parts = {{"Tun", "00–06"}, {"Ertalab", "06–12"}, {"Kunduzi", "12–18"}, {"Kechqurun", "18–24"}};
        for (int i = 0; i < 4; i++) {
            LinearLayout top = Ui.row(this);
            top.setPadding(0, i == 0 ? 0 : dp(12), 0, dp(6));
            top.addView(Ui.text(this, parts[i][0], 14.5f, Ui.INK, true));
            TextView range = Ui.text(this, "  " + parts[i][1], 12.5f, Ui.MUTED, false);
            top.addView(range, new LinearLayout.LayoutParams(0, -2, 1));
            partTime[i] = Ui.text(this, "—", 13, Ui.INK, true);
            top.addView(partTime[i]);
            c.addView(top);
            partBar[i] = new Charts.Stack(this);
            c.addView(partBar[i], new LinearLayout.LayoutParams(-1, dp(10)));
            partDom[i] = Ui.text(this, "", 12.5f, Ui.MUTED, false);
            partDom[i].setPadding(0, dp(5), 0, 0);
            c.addView(partDom[i]);
        }
        return c;
    }

    private View timelineCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "Bugungi vaqt chizig‘i"));
        timeline = new Charts.Timeline(this);
        c.addView(timeline, new LinearLayout.LayoutParams(-1, dp(46)));
        return c;
    }

    private View insightsCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "Xulosa"));
        insights = Ui.text(this, "—", 14.5f, Ui.INK, false);
        insights.setLineSpacing(dp(5), 1f);
        c.addView(insights);
        return c;
    }

    private View settingsCard() {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.section(this, "Sozlamalar"));
        Button bat = Ui.button(this, "Batareya cheklovini o‘chirish", Ui.LINE, Ui.INK);
        bat.setOnClickListener(v -> askBattery());
        c.addView(bat, new LinearLayout.LayoutParams(-1, dp(46)));
        footer = Ui.text(this, "", 12.5f, Ui.MUTED, false);
        footer.setPadding(0, dp(12), 0, 0);
        footer.setLineSpacing(dp(3), 1f);
        c.addView(footer);
        return c;
    }

    // ---------- yangilash ----------

    @Override protected void onResume() {
        super.onResume();
        visible = true;
        h.post(local);
        new Thread(this::pollLoop, "har-poll").start();
    }

    @Override protected void onPause() {
        visible = false;
        h.removeCallbacks(local);
        super.onPause();
    }

    /** Xizmat holatidan (tarmoqsiz) yangilanadigan qism. */
    private final Runnable local = new Runnable() {
        @Override public void run() {
            boolean on = SensorService.running;
            startBtn.setText(on ? "To‘xtatish" : "Boshlash");
            ((android.graphics.drawable.GradientDrawable) startBtn.getBackground()).setColor(on ? Ui.TERRA : Ui.GREEN);
            calibMsg.setText(SensorService.calibMsg);
            calibMsg.setVisibility(SensorService.calibMsg.isEmpty() ? View.GONE : View.VISIBLE);
            boolean rec = SensorService.recClass >= 0;
            recBtn.setEnabled(!rec);
            recBtn.setAlpha(rec ? 0.5f : 1f);
            recBtn.setText(rec ? "Yozilmoqda…" : "Yozib olish (60 s)");
            recMsg.setText(SensorService.recMsg);
            recMsg.setVisibility(SensorService.recMsg.isEmpty() ? View.GONE : View.VISIBLE);
            int[] pc = SensorService.personalCounts;
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < pc.length; i++) if (pc[i] > 0) sb.append(sb.length() > 0 ? " · " : "").append(Ui.CLASSES[i]).append(' ').append(pc[i]);
            recCounts.setText(sb.length() > 0 ? "Saqlangan namunalar: " + sb : "Hali shaxsiy namuna yo‘q");
            h.postDelayed(this, 500);
        }
    };

    private void pollLoop() {
        while (visible) {
            final JSONObject fs = DayLog.get(this).summary();
            h.post(() -> render(fs));
            try { Thread.sleep(2000); } catch (InterruptedException e) { break; }
        }
    }

    private void render(JSONObject s) {
        boolean live = SensorService.running;
        Ui.setPill(conn, live ? "● Jonli" : "● To‘xtatilgan", live);

        JSONObject cur = s.optJSONObject("current");
        if (live && cur != null) {
            int c = cur.optInt("cls");
            nowAct.setText(Ui.CLASSES[c]);
            nowAct.setTextColor(Ui.CLS[c]);
            nowSub.setText(String.format(Locale.US, "%s davomida · ishonch %.0f%%",
                    Ui.dur(cur.optDouble("since_s")), SensorService.confidence * 100));
        } else {
            nowAct.setText(SensorService.running ? "Signal yig‘ilmoqda…" : "—");
            nowAct.setTextColor(Ui.MUTED);
            nowSub.setText(SensorService.running ? "Bir necha soniya kuting" : "Kuzatishni boshlash uchun «Boshlash»ni bosing");
        }

        double[] t = arr(s.optJSONArray("totals"), DayLog.N);
        double sum = 0;
        for (double v : t) sum += v;
        tileVal[0].setText(Ui.dur(s.optDouble("active_s")));
        tileVal[1].setText(Ui.dur(t[4]));
        tileVal[2].setText(Ui.dur(t[5]));
        tileVal[3].setText(Ui.dur(t[6]));

        donut.set(t, Ui.durShort(sum), "kuzatildi");
        for (int i = 0; i < DayLog.N; i++) {
            legVal[i].setText(Ui.dur(t[i]));
            legPct[i].setText(sum > 0 ? Math.round(t[i] / sum * 100) + "%" : "");
        }
        String first = s.optString("first", ""), last = s.optString("last", "");
        tracked.setText(sum > 0 && !first.equals("null")
                ? "Kuzatuv: " + first + " – " + last + " · faol maqsad: " + Ui.dur(s.optDouble("active_s")) + " / 30 daq"
                : "Bugun hali kuzatuv bo‘lmagan");

        JSONArray hj = s.optJSONArray("hourly");
        double[][] hr = new double[24][DayLog.N];
        for (int i = 0; hj != null && i < 24; i++) hr[i] = arr(hj.optJSONArray(i), DayLog.N);
        double nowS = s.optDouble("now_s", -1);
        hourly.set(hr, nowS >= 0 ? (int) (nowS / 3600) : -1);

        JSONArray pj = s.optJSONArray("parts");
        for (int i = 0; pj != null && i < 4; i++) {
            JSONObject pt = pj.optJSONObject(i);
            double[] pv = arr(pt.optJSONArray("totals"), DayLog.N);
            partBar[i].set(pv);
            double tot = pt.optDouble("total");
            partTime[i].setText(tot > 0 ? Ui.dur(tot) : "—");
            if (pt.isNull("dominant")) partDom[i].setText("Ma’lumot yo‘q");
            else {
                int d = pt.optInt("dominant");
                partDom[i].setText("Asosan: " + Ui.CLASSES[d].toLowerCase() + " (" + Math.round(pv[d] / Math.max(tot, 1) * 100) + "%)");
            }
        }

        JSONArray sj = s.optJSONArray("segments");
        double[][] segs = new double[sj == null ? 0 : sj.length()][];
        for (int i = 0; i < segs.length; i++) segs[i] = arr(sj.optJSONArray(i), 3);
        timeline.set(segs, nowS);

        JSONArray ij = s.optJSONArray("insights");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; ij != null && i < ij.length(); i++) sb.append(i > 0 ? "\n" : "").append("•  ").append(ij.optString(i));
        insights.setText(sb.toString());

        footer.setText(String.format(Locale.US,
                "Sensor: %.0f Hz · kalibrlangan: %s · bitta oyna %.1f ms\nModel: %s\nInternet va noutbuk kerak emas: ma’lumot telefondan chiqmaydi",
                SensorService.hz, SensorService.calibrated ? "ha" : "yo‘q", SensorService.inferMs,
                SensorService.modelInfo.isEmpty() ? "CNN, telefonning o‘zida" : SensorService.modelInfo));
    }

    private static double[] arr(JSONArray a, int n) {
        double[] r = new double[n];
        for (int i = 0; a != null && i < n && i < a.length(); i++) r[i] = a.optDouble(i);
        return r;
    }

    // ---------- amallar ----------

    @Override
    protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        handleIntent(i);
    }

    /** adb orqali boshqarish: am start -n uz.har.sensor/.MainActivity --es action start|stop|calibrate */
    private void handleIntent(Intent i) {
        String a = i != null ? i.getStringExtra("action") : null;
        if (SensorService.ACTION_RECORD.equals(a)) {
            selCls = i.getIntExtra("cls", selCls);
            paintChips();
            startForegroundService(new Intent(this, SensorService.class).setAction(a).putExtra("cls", selCls));
        } else if (a != null) send(a);
    }

    private void send(String action) {
        Intent i = new Intent(this, SensorService.class).setAction(action);
        if (SensorService.ACTION_STOP.equals(action)) startService(i);
        else startForegroundService(i);
    }

    private void askBattery() {
        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        if (pm.isIgnoringBatteryOptimizations(getPackageName())) {
            SensorService.calibMsg = "Batareya cheklovi allaqachon o‘chirilgan ✓";
            return;
        }
        startActivity(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName())));
    }

    private int dp(float v) { return Ui.dp(this, v); }
}
