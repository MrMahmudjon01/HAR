package uz.har.sensor;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * Shaxsiy namunalar: foydalanuvchi o'zi yozib olgan oynalar (masalan, o'zi qanday yotishi) eslab qolinadi
 * va model javobi ular bilan to'g'rilanadi (eng yaqin qo'shnilar, k=7). Hammasi telefonda.
 * Belgi: HarModel.lastFeature. Sinf ALL_CLASSES indeksida saqlanadi (model almashsa ham to'g'ri).
 * Usul Python'da sinalgan: oddiy holatda 95,9% → 97,9%, telefon boshqacha turganda 76,1% → 89,1%.
 */
public final class Personal {
    static final int MAX_PER_CLASS = 400, KNN = 7;
    private final File file;
    private final List<float[]> feats = new ArrayList<>();
    private final List<Integer> cls = new ArrayList<>();

    public Personal(File f) {
        file = f;
        if (!f.exists()) return;
        try (DataInputStream in = new DataInputStream(new FileInputStream(f))) {
            int n = in.readInt();
            for (int i = 0; i < n; i++) {
                int c = in.readInt(), dim = in.readInt();
                float[] v = new float[dim];
                for (int k = 0; k < dim; k++) v[k] = in.readFloat();
                cls.add(c);
                feats.add(v);
            }
        } catch (IOException e) {
            feats.clear();
            cls.clear();
        }
    }

    public synchronized void add(int allCls, float[] feat) {
        if (feat == null) return;
        int have = 0, first = -1;
        for (int i = 0; i < cls.size(); i++) if (cls.get(i) == allCls) { have++; if (first < 0) first = i; }
        if (have >= MAX_PER_CLASS) { cls.remove(first); feats.remove(first); }   // eng eskisi chiqadi
        cls.add(allCls);
        feats.add(feat.clone());
    }

    public synchronized void save() {
        try (DataOutputStream o = new DataOutputStream(new FileOutputStream(file))) {
            o.writeInt(feats.size());
            for (int i = 0; i < feats.size(); i++) {
                float[] v = feats.get(i);
                o.writeInt(cls.get(i));
                o.writeInt(v.length);
                for (float x : v) o.writeFloat(x);
            }
        } catch (IOException ignored) {}
    }

    public synchronized void clear() {
        feats.clear();
        cls.clear();
        file.delete();
    }

    /** Har bir sinf (ALL_CLASSES) bo'yicha namunalar soni. */
    public synchronized int[] counts() {
        int[] r = new int[HarModel.ALL_CLASSES.length];
        for (int c : cls) r[c]++;
        return r;
    }

    /** Model ehtimolliklarini (model sinflari tartibida) shaxsiy namunalar bilan to'g'rilaydi. */
    public synchronized float[] adjust(float[] p, float[] feat, int[] classIds) {
        int n = feats.size();
        if (n == 0 || feat == null) return p;
        double[] d2 = new double[n];
        for (int i = 0; i < n; i++) {
            float[] v = feats.get(i);
            if (v.length != feat.length) { d2[i] = Double.MAX_VALUE; continue; }
            double s = 0;
            for (int k = 0; k < v.length; k++) { double t = v[k] - feat[k]; s += t * t; }
            d2[i] = s;
        }
        int kn = Math.min(KNN, n);
        int[] idx = new int[kn];
        boolean[] used = new boolean[n];
        for (int j = 0; j < kn; j++) {
            int best = -1;
            for (int i = 0; i < n; i++) if (!used[i] && (best < 0 || d2[i] < d2[best])) best = i;
            used[best] = true;
            idx[j] = best;
        }
        if (d2[idx[0]] == Double.MAX_VALUE) return p;
        double[] knn = new double[p.length];
        double sum = 0;
        for (int j = 0; j < kn; j++) {
            int k = modelIndex(cls.get(idx[j]), classIds);
            if (k < 0) continue;
            double w = Math.exp(-d2[idx[j]] / 0.25);
            knn[k] += w;
            sum += w;
        }
        if (sum <= 0) return p;
        double dmin = Math.sqrt(d2[idx[0]]);
        double a = 0.85 * Math.max(0, Math.min(1, (1.4 - dmin) / 0.8));   // yaqin bo'lsa – shaxsiy namunalar kuchliroq
        float[] out = new float[p.length];
        for (int k = 0; k < p.length; k++) out[k] = (float) ((1 - a) * p[k] + a * knn[k] / sum);
        return out;
    }

    private static int modelIndex(int allCls, int[] classIds) {
        for (int k = 0; k < classIds.length; k++) if (classIds[k] == allCls) return k;
        return -1;
    }
}
