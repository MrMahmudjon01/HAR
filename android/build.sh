#!/usr/bin/env bash
# HAR sensor ilovasini Gradle'siz yig'ish va telefonga o'rnatish.
#   ./build.sh            → build/har-sensor.apk
#   ./build.sh install    → yig'ib, ulangan telefonga o'rnatadi va ochadi
set -euo pipefail
cd "$(dirname "$0")"

SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
BT="$SDK/build-tools/35.0.0"
JAR="$SDK/platforms/android-35/android.jar"
JDK="${JAVA_HOME:-$(ls -d /snap/clion/*/jbr /snap/pycharm-community/*/jbr 2>/dev/null | tail -1)}"

export PATH="$JDK/bin:$PATH"
rm -rf build && mkdir -p build/classes build/dex build/gen build/res
"$BT/aapt2" compile --dir res -o build/res/res.zip
"$BT/aapt2" link -o build/base.apk --manifest AndroidManifest.xml -I "$JAR" -R build/res/res.zip \
  --java build/gen --auto-add-overlay \
  --min-sdk-version 26 --target-sdk-version 35 --version-code 2 --version-name 2.0
"$JDK/bin/javac" --release 17 -nowarn -encoding UTF-8 -cp "$JAR" -d build/classes $(find src build/gen -name '*.java')
"$BT/d8" --release --min-api 26 --lib "$JAR" --output build/dex $(find build/classes -name '*.class')
(cd build/dex && zip -q ../base.apk classes.dex)
"$BT/zipalign" -f 4 build/base.apk build/aligned.apk
"$BT/apksigner" sign --ks "$HOME/.android/debug.keystore" --ks-pass pass:android \
  --key-pass pass:android --ks-key-alias androiddebugkey --out build/har-sensor.apk build/aligned.apk
echo "Tayyor: $(pwd)/build/har-sensor.apk ($(du -h build/har-sensor.apk | cut -f1))"

if [[ "${1:-}" == "install" ]]; then
  adb install -r build/har-sensor.apk
  adb shell am start -n uz.har.sensor/.MainActivity
fi
