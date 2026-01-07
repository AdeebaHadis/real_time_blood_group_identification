#!/usr/bin/env python3
import requests
import sys
import os
import struct
import time

# ⚠️ CONFIGURATION - Update these!
SERIAL_PORT = "COM4"  # Change to YOUR ESP32 port!
BAUD_RATE = 57600
TEMP_IMAGE = "temp_fingerprint.bmp"
API_URL = "http://localhost:5000/predict"
TIMEOUT_SECONDS = 30  # how long to wait for a finger start signature

IMAGE_WIDTH = 256
IMAGE_HEIGHT = 288
IMAGE_DEPTH = 8
IMAGE_START_SIGNATURE = b'\xAA'  # expected start byte from sensor

print("=" * 60)
print("🩸 Blood Group Detection System")
print("=" * 60)
print(f"📡 Port: {SERIAL_PORT}")
print(f"🌐 API: {API_URL}")
print("=" * 60)


def assemble_bmp_header(width, height, depth, include_palette=True):
    bmpHeader = struct.Struct("<2s3L LLl2H6L")
    bmpPaletteEntry = struct.Struct("4B")

    byteWidth = ((depth * width + 31) // 32) * 4
    numColours = 2 ** depth
    bmpPaletteSize = bmpPaletteEntry.size * numColours
    imageSize = byteWidth * height

    if include_palette:
        fileSize = bmpHeader.size + bmpPaletteSize + imageSize
        rasterOffset = bmpHeader.size + bmpPaletteSize
    else:
        fileSize = bmpHeader.size + imageSize
        rasterOffset = bmpHeader.size

    BMP_INFOHEADER_SZ = 40
    TYPICAL_PIXELS_PER_METER = 2835

    bmpHeaderBytes = bmpHeader.pack(b"BM", fileSize, 0, rasterOffset,
                                    BMP_INFOHEADER_SZ, width, -height, 1, depth,
                                    0, imageSize, TYPICAL_PIXELS_PER_METER, TYPICAL_PIXELS_PER_METER, 0, 0)

    if include_palette:
        bmpPaletteBytes = []
        for index in range(numColours):
            R = G = B = A = index
            bmpPaletteBytes.append(bmpPaletteEntry.pack(R, G, B, A))
        return bmpHeaderBytes + b''.join(bmpPaletteBytes)

    return bmpHeaderBytes


def capture_from_serial(port_name, baud_rate, out_filename, timeout_seconds=60, max_retries=3):
    try:
        import serial
    except Exception as e:
        print("pyserial not available:", e)
        return False

    retry = 0
    while retry < max_retries:
        try:
            ser = serial.Serial(port_name, baud_rate, timeout=1, inter_byte_timeout=1)
            # give device a moment
            time.sleep(0.2)
            ser.reset_input_buffer()
            ser.reset_output_buffer()
        except Exception as e:
            print('Port open failed:', e)
            return False

        try:
            with open(out_filename, 'wb') as outFile:
                outFile.write(assemble_bmp_header(IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH, True))

                # wait for start signature
                curr = b''
                start_time = time.time()
                print(f"⏳ Waiting up to {timeout_seconds}s for fingerprint data (attempt {retry+1}/{max_retries})...")
                while curr != IMAGE_START_SIGNATURE:
                    curr = ser.read(1)
                    if curr == IMAGE_START_SIGNATURE:
                        break
                    if time.time() - start_time > timeout_seconds:
                        print('⌛ Timeout waiting for image start signature (no finger detected).')
                        raise TimeoutError("start_signature_timeout")

                # expected number of raw payload bytes from sensor
                total_bytes_expected = (IMAGE_WIDTH * IMAGE_HEIGHT) // 2
                bytes_received = 0
                chunk_size = 1024
                # read loop: read exact bytes; if timeout occurs, raise
                while bytes_received < total_bytes_expected:
                    to_read = min(chunk_size, total_bytes_expected - bytes_received)
                    chunk = ser.read(to_read)
                    if not chunk:
                        # no data during read -> treat as timeout/incomplete
                        print('⚠️ Read timed out during image transfer — incomplete image.')
                        raise TimeoutError("read_timeout")
                    # write each byte duplicated (original behaviour)
                    for b in chunk:
                        outFile.write(bytes([b]) * 2)
                    bytes_received += len(chunk)

                # drain small trailing bytes
                time.sleep(0.01)
                while ser.in_waiting:
                    ser.read(ser.in_waiting)

            # Validate file size
            actual_size = os.path.getsize(out_filename)
            # compute expected image bytes (byteWidth * height) + header len
            byteWidth = ((IMAGE_DEPTH * IMAGE_WIDTH + 31) // 32) * 4
            expected_image_size = byteWidth * IMAGE_HEIGHT
            expected_total = len(assemble_bmp_header(IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH, True)) + expected_image_size

            if actual_size < expected_total * 0.9:
                print(f"⚠️ Captured file too small: {actual_size} bytes (expected ~{expected_total}).")
                raise IOError("incomplete_file")
            print(f"[Image saved to {out_filename}] ({actual_size} bytes)")
            ser.close()
            return True

        except (TimeoutError, IOError) as e:
            retry += 1
            print(f"Attempt {retry} failed: {e}. Retrying...")
            try:
                ser.close()
            except:
                pass
            time.sleep(0.5)  # small pause before retry

        except Exception as e:
            print('getFingerprint failed:', e)
            try:
                ser.close()
            except:
                pass
            return False

    print("❌ All capture attempts failed.")
    return False


# ---- Main flow ----
print("\n👆 Place finger on sensor (or press Ctrl+C to cancel)...")
ok = capture_from_serial(SERIAL_PORT, BAUD_RATE, TEMP_IMAGE, timeout_seconds=TIMEOUT_SECONDS)
if not ok:
    print("\n❌ No fingerprint captured. Exiting without sending any data.")
    sys.exit(0)

# double-check file exists and is non-empty
if not os.path.exists(TEMP_IMAGE) or os.path.getsize(TEMP_IMAGE) == 0:
    print("❌ Image file not created or empty. Exiting.")
    sys.exit(1)

print(f"✅ Image captured: {TEMP_IMAGE}")

# Step 2: Send to Flask
print("\n🧠 Analyzing with ML models...")
print("⏳ Please wait...\n")

try:
    with open(TEMP_IMAGE, 'rb') as f:
        files = {'image': f}
        response = requests.post(API_URL, files=files, timeout=30)

    if response.status_code == 200:
        result = response.json()

        # Print header
        print("=" * 60)
        print("🎉 PREDICTION RESULT")
        print("=" * 60)

        # Final prediction
        final_bg = result.get('blood_group', 'N/A')
        final_conf = result.get('confidence')
        models_used = result.get('models_used', result.get('models_used', 'N/A'))

        print(f"🩸 Blood Group: {final_bg}")
        if final_conf is not None:
            try:
                print(f"📊 Confidence: {final_conf:.1%}")
            except Exception:
                print(f"📊 Confidence: {final_conf}")
        else:
            print("📊 Confidence: N/A")
        print(f"⚙️  Models Used: {models_used}\n")

        # Individual model results
        print("📋 Individual Model Results:")
        indiv = result.get('individual_predictions') or result.get('models') or {}

        # Helper to nicely print a model entry
        def print_model_entry(name, entry):
            if not entry:
                print(f"   • {name:15s}: {'-':4s}")
                return
            bg = entry.get('blood_group') if isinstance(entry, dict) else entry
            conf = entry.get('confidence') if isinstance(entry, dict) else None

            # If entry contains 'probs' dict, print top-3 probabilities as well
            probs = None
            if isinstance(entry, dict) and 'probs' in entry and isinstance(entry['probs'], dict):
                probs = entry['probs']

            if bg is None:
                display = '-'
            else:
                display = str(bg)

            if conf is None:
                conf_s = '-'
            else:
                try:
                    conf_s = f"{conf:.1%}"
                except Exception:
                    conf_s = str(conf)

            print(f"   • {name:15s}: {display:4s} ({conf_s})")

            # print top-3 probs if available
            if probs:
                try:
                    # probs is a dict label->value
                    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:5]
                    line = "      Top probs: " + ", ".join([f"{lbl}:{val:.1%}" for lbl, val in sorted_probs])
                    print(line)
                except Exception:
                    pass

        print_model_entry('mobilenet', indiv.get('mobilenet'))
        print_model_entry('resnet18', indiv.get('resnet18'))
        print_model_entry('resnet50_svm', indiv.get('resnet50_svm'))

        # Visualizations (if provided by server)
        vis = result.get('visualizations')
        if vis:
            print("\n🖼️ Visualizations saved on server:")
            # If vis is a dict of keys->paths, pretty print
            try:
                # if nested dict with files
                if isinstance(vis, dict):
                    for k, v in vis.items():
                        if isinstance(v, dict):
                            # nested results (e.g., minutiae info)
                            print(f"   {k}:")
                            for kk, vv in v.items():
                                print(f"      {kk}: {vv}")
                        else:
                            print(f"   {k}: {v}")
                else:
                    print("   ", vis)
            except Exception as e:
                print("   Could not parse visualizations:", e)

        print("=" * 60)

    else:
        print(f"❌ API Error {response.status_code}")
        try:
            print(response.text)
        except Exception:
            pass

except requests.exceptions.ConnectionError:
    print("❌ Cannot connect to Flask!")
    print("💡 Start Flask: python backend/app.py")

except Exception as e:
    print(f"❌ Prediction failed: {e}")

print(f"\n💾 Image saved: {TEMP_IMAGE}")
print("✅ Done!\n")
