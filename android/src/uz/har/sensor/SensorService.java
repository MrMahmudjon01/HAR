package uz.har.sensor;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ServiceInfo;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Fonda ishlaydigan xizmat: akselerometr (gravitatsiya bilan, m/s²) va giroskopni ~50 Hz da o'qiydi,
 * signalni Pipeline orqali UCI ko'rinishiga keltiradi va CNN modelini TELEFONNING O'ZIDA hisoblaydi.
 * Noutbuk ham, internet ham kerak emas. Natija DayLog ga yoziladi. Ekran o'chsa ham ishlaydi.
 */
public class SensorService extends Service implements SensorEventListener {
    public static final String ACTION_START = "start", ACTION_STOP = "stop", ACTION_CALIBRATE = "calibrate",
            ACTION_RECORD = "record", ACTION_CLEAR = "clear";
    static final long REC_DELAY_MS = 5000, REC_MS = 60000;
    static final int REC_SKIP = 2;   // holatga o'tish paytidagi birinchi oynalar olinmaydi
    static final int NOTIF_ID = 1;
    static final double RAD2DEG = 180.0 / Math.PI;

    // Activity ko'rsatishi uchun holat
    static volatile boolean running = false, calibrated = false;
    static volatile String activity = "—", status = "To‘xtatilgan", calibMsg = "", modelInfo = "";
    static volatile double hz = 0, confidence = 0, inferMs = 0;
    // o'rgatish (shaxsiy namunalar)
    static volatile int recClass = -1, recCount = 0;
    static volatile long recStart = 0;
    static volatile String recMsg = "";
    static volatile int[] personalCounts = new int[HarModel.ALL_CLASSES.length];

    private SensorManager sm;
    private PowerManager.WakeLock wakeLock;
    private Thread worker;
    private HarModel model;
    private Pipeline pipe;
    private Personal personal;
    private int recSeen = 0;
    private final List<double[]> buf = new ArrayList<>();
    private List<double[]> calib = null;
    private long calibUntil = 0;
    private final float[] gyro = new float[3];
    private final ArrayDeque<float[]> recent = new ArrayDeque<>();   // silliqlash: oxirgi 3 oyna
    private long lastNotif = 0;

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String a = intent != null ? intent.getAction() : ACTION_START;
        if (ACTION_STOP.equals(a)) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (!running) start();
        if (ACTION_CALIBRATE.equals(a)) {
            synchronized (buf) {
                calib = new ArrayList<>();
                calibUntil = System.currentTimeMillis() + 5000;
            }
            calibMsg = "Kalibrlash: telefonni odatdagi joyiga qo‘yib, 5 soniya qimirlamay tik turing…";
        }
        if (ACTION_RECORD.equals(a) && intent != null) {
            int c = intent.getIntExtra("cls", -1);
            if (c >= 0 && c < HarModel.ALL_CLASSES.length) {
                recSeen = 0;
                recCount = 0;
                recStart = System.currentTimeMillis() + REC_DELAY_MS;
                recClass = c;
                recMsg = "5 soniya ichida «" + HarModel.ALL_CLASSES[c] + "» holatiga o‘ting. Telefon titraganda yozish boshlanadi (60 s).";
                buzz(new long[]{0, 60});
            }
        }
        if (ACTION_CLEAR.equals(a) && personal != null) {
            personal.clear();
            personalCounts = personal.counts();
            recMsg = "Shaxsiy namunalar o‘chirildi";
        }
        return START_STICKY;
    }

    private void start() {
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("har", "Harakat kuzatuvi", NotificationManager.IMPORTANCE_LOW));
        Notification n = notification("Ishga tushmoqda…");
        if (Build.VERSION.SDK_INT >= 29) startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        else startForeground(NOTIF_ID, n);

        try {
            model = new HarModel(getResources().openRawResource(R.raw.har_model));
        } catch (Exception e) {
            status = "Model yuklanmadi: " + e.getMessage();
            stopSelf();
            return;
        }
        modelInfo = String.format(Locale.US, "CNN (kenglik %d, %d sinf), telefonning o‘zida", model.width, model.K);
        pipe = new Pipeline(loadRotation(), model);
        personal = new Personal(new java.io.File(getFilesDir(), "personal.bin"));
        personalCounts = personal.counts();

        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "har:sensor");
        wakeLock.acquire();

        sm = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
        sm.registerListener(this, sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER), 20000);  // 50 Hz
        sm.registerListener(this, sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE), 20000);

        running = true;
        status = "Ishlayapti";
        worker = new Thread(this::loop, "har-worker");
        worker.start();
    }

    @Override
    public void onSensorChanged(SensorEvent e) {
        if (e.sensor.getType() == Sensor.TYPE_GYROSCOPE) {
            System.arraycopy(e.values, 0, gyro, 0, 3);
            return;
        }
        double[] row = {e.timestamp / 1e6, e.values[0], e.values[1], e.values[2],
                gyro[0] * RAD2DEG, gyro[1] * RAD2DEG, gyro[2] * RAD2DEG};
        synchronized (buf) {
            buf.add(row);
            if (calib != null) calib.add(row);
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    private void loop() {
        long t0 = System.currentTimeMillis();
        int count = 0;
        DayLog log = DayLog.get(this);
        while (running) {
            try { Thread.sleep(250); } catch (InterruptedException ie) { break; }
            List<double[]> batch, calibDone = null;
            synchronized (buf) {
                batch = new ArrayList<>(buf);
                buf.clear();
                if (calib != null && System.currentTimeMillis() > calibUntil) {
                    calibDone = calib;
                    calib = null;
                }
            }
            count += batch.size();
            long dt = System.currentTimeMillis() - t0;
            if (dt > 2000) { hz = count * 1000.0 / dt; count = 0; t0 = System.currentTimeMillis(); }
            if (calibDone != null) doCalibrate(calibDone);

            for (double[] row : batch) {
                for (float[][] w : pipe.push(row)) {
                    long s = System.nanoTime();
                    float[] p = model.predict(w);
                    float[] feat = model.lastFeature;
                    recordWindow(feat);
                    p = personal.adjust(p, feat, model.classIds);
                    double ms = (System.nanoTime() - s) / 1e6;
                    inferMs = inferMs == 0 ? ms : 0.8 * inferMs + 0.2 * ms;
                    recent.addLast(p);
                    if (recent.size() > 3) recent.removeFirst();
                    float[] avg = new float[model.K];
                    for (float[] q : recent) for (int k = 0; k < model.K; k++) avg[k] += q[k] / recent.size();
                    int c = 0;
                    for (int k = 1; k < model.K; k++) if (avg[k] > avg[c]) c = k;
                    activity = model.className(c);
                    confidence = avg[c];
                    log.add(model.classIds[c], avg[c]);
                }
            }
            long now = System.currentTimeMillis();
            if (now - lastNotif > 1000) {
                lastNotif = now;
                String txt = String.format(Locale.US, "%s · %.0f%%", activity, confidence * 100);
                getSystemService(NotificationManager.class).notify(NOTIF_ID, notification(txt));
            }
        }
    }

    /** O'rgatish rejimi: kechikishdan keyin REC_MS davomida oynalarni shaxsiy namuna sifatida saqlaydi. */
    private void recordWindow(float[] feat) {
        int c = recClass;
        if (c < 0) return;
        long now = System.currentTimeMillis();
        if (now < recStart) return;
        if (recSeen == 0) buzz(new long[]{0, 250});                  // yozish boshlandi
        recSeen++;
        if (recSeen > REC_SKIP) {
            personal.add(c, feat);
            recCount++;
        }
        long left = Math.max(0, recStart + REC_MS - now);
        recMsg = String.format(Locale.US, "Yozilmoqda: %s · %d namuna · %d s qoldi",
                HarModel.ALL_CLASSES[c], recCount, left / 1000);
        if (now >= recStart + REC_MS) {
            recClass = -1;
            personal.save();
            personalCounts = personal.counts();
            recMsg = "Tayyor ✓ «" + HarModel.ALL_CLASSES[c] + "»: " + recCount + " ta yangi namuna saqlandi";
            buzz(new long[]{0, 200, 150, 200});                      // tugadi
        }
    }

    private void buzz(long[] pattern) {
        try {
            android.os.Vibrator v = Build.VERSION.SDK_INT >= 31
                    ? ((android.os.VibratorManager) getSystemService(Context.VIBRATOR_MANAGER_SERVICE)).getDefaultVibrator()
                    : (android.os.Vibrator) getSystemService(Context.VIBRATOR_SERVICE);
            v.vibrate(android.os.VibrationEffect.createWaveform(pattern, -1));
        } catch (Exception ignored) {}
    }

    /** Telefon qanday turganidan qat'i nazar (cho'ntak, bel, qo'l) gravitatsiya yo'nalishini o'lchaydi.
     *  Faqat telefon qimirlamay turganini tekshiradi – yurayotganda kalibrlash noto'g'ri bo'ladi. */
    private void doCalibrate(List<double[]> rows) {
        if (rows.size() < 100) { calibMsg = "Kalibrlash uchun ma’lumot yetarli emas, qayta urinib ko‘ring"; return; }
        List<double[]> acc = new ArrayList<>();
        double m = 0, m2 = 0;
        for (double[] r : rows) {
            acc.add(new double[]{r[1], r[2], r[3]});
            double g = Math.sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
            m += g; m2 += g * g;
        }
        m /= rows.size();
        double sd = Math.sqrt(Math.max(0, m2 / rows.size() - m * m));
        if (sd > 0.6 || Math.abs(m - Pipeline.G) > 1.5) {
            calibMsg = String.format(Locale.US, "Qabul qilinmadi: telefon qimirladi (±%.1f m/s²). Qimirlamay tik turib qayta bosing", sd);
            return;
        }
        Pipeline.Calib c = Pipeline.calibrate(acc, model.uciStandG);
        SharedPreferences.Editor e = getSharedPreferences("har", MODE_PRIVATE).edit();
        StringBuilder sb = new StringBuilder();
        for (double[] r : c.rotation) for (double v : r) sb.append(v).append(',');
        e.putString("rotation", sb.toString()).apply();
        pipe = new Pipeline(c.rotation, model);
        recent.clear();
        calibrated = true;
        calibMsg = "Kalibrlandi ✓ Telefonni shu holatda olib yuring";
    }

    private double[][] loadRotation() {
        String s = getSharedPreferences("har", MODE_PRIVATE).getString("rotation", null);
        calibrated = false;
        if (s == null) return null;
        String[] p = s.split(",");
        if (p.length < 9) return null;
        double[][] r = new double[3][3];
        for (int i = 0; i < 9; i++) r[i / 3][i % 3] = Double.parseDouble(p[i]);
        calibrated = true;
        return r;
    }

    private Notification notification(String text) {
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE);
        PendingIntent stop = PendingIntent.getService(this, 1,
                new Intent(this, SensorService.class).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, "har")
                .setSmallIcon(R.drawable.ic_stat_walk)
                .setColor(Ui.GREEN)
                .setContentTitle(text)
                .setContentText("Harakat kuzatilmoqda · ochish uchun bosing")
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(open)
                .addAction(new Notification.Action.Builder(null, "To‘xtatish", stop).build())
                .build();
    }

    @Override
    public void onDestroy() {
        running = false;
        status = "To‘xtatilgan";
        if (recClass >= 0 && personal != null) { personal.save(); recClass = -1; recMsg = "Yozish to‘xtatildi, " + recCount + " namuna saqlandi"; }
        if (sm != null) sm.unregisterListener(this);
        if (worker != null) worker.interrupt();
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) { return null; }
}
