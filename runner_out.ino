#include <Wire.h>

#define ECG_PIN      A0
#define LEADS_OFF_P  10
#define LEADS_OFF_N  11

#define MPU6050_ADDR  0x68
#define PWR_MGMT_1    0x6B
#define ACCEL_XOUT_H  0x3B
#define ACCEL_CONFIG  0x1C
#define DLPF_CONFIG   0x1A
#define ACCEL_SCALE   16384.0f

#define SAMPLE_PERIOD_US  4000UL

unsigned long lastSampleTime = 0;

// ──────────────────────────────
void mpu6050_write(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission(true);
}

// ──────────────────────────────
void mpu6050_init() {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x75);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU6050_ADDR, 1, true);
  uint8_t who = Wire.read();

  Serial.print("WHO_AM_I = 0x");
  Serial.println(who, HEX);

  // Clone MPU6050 chips allowed — 0x68, 0x70, 0x72 sab valid
  if (who == 0xFF || who == 0x00) {
    Serial.println("ERROR: MPU6050 nahi mila!");
    pinMode(LED_BUILTIN, OUTPUT);
    while (true) {
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      delay(200);
    }
  }

  Serial.println("MPU6050 mil gaya! Init ho raha hai...");

  // Wake up
  mpu6050_write(PWR_MGMT_1,   0x00);
  delay(100);

  // +-2g full scale
  mpu6050_write(ACCEL_CONFIG,  0x00);

  // DLPF 44Hz
  mpu6050_write(DLPF_CONFIG,   0x03);

  // Sample rate divider
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x19);
  Wire.write(0x01);
  Wire.endTransmission(true);

  Serial.println("MPU6050 ready!");
}

// ──────────────────────────────
void mpu6050_read_accel(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU6050_ADDR, 6, true);

  int16_t rawX = (Wire.read() << 8) | Wire.read();
  int16_t rawY = (Wire.read() << 8) | Wire.read();
  int16_t rawZ = (Wire.read() << 8) | Wire.read();

  ax = rawX / ACCEL_SCALE;
  ay = rawY / ACCEL_SCALE;
  az = rawZ / ACCEL_SCALE;
}

// ──────────────────────────────
void setup() {
  Serial.begin(115200);

  pinMode(LEADS_OFF_P, INPUT);
  pinMode(LEADS_OFF_N, INPUT);
  pinMode(LED_BUILTIN, OUTPUT);

  Wire.begin();
  Wire.setClock(400000);

  Serial.println("System start ho raha hai...");

  mpu6050_init();

  // Ready flash
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_BUILTIN, HIGH);
    delay(100);
    digitalWrite(LED_BUILTIN, LOW);
    delay(100);
  }

  Serial.println("# ECG_RAW,ACCEL_X,ACCEL_Y,ACCEL_Z,LEADS_OK");
  lastSampleTime = micros();
}

// ──────────────────────────────
void loop() {
  unsigned long now = micros();
  if (now - lastSampleTime < SAMPLE_PERIOD_US) return;
  lastSampleTime += SAMPLE_PERIOD_US;

  bool leadsOk = !(digitalRead(LEADS_OFF_P) || digitalRead(LEADS_OFF_N));

  int ecgRaw = analogRead(ECG_PIN);

  float ax, ay, az;
  mpu6050_read_accel(ax, ay, az);

  Serial.print(ecgRaw);
  Serial.print(',');
  Serial.print(ax, 4);
  Serial.print(',');
  Serial.print(ay, 4);
  Serial.print(',');
  Serial.print(az, 4);
  Serial.print(',');
  Serial.println(leadsOk ? 1 : 0);

  digitalWrite(LED_BUILTIN, !leadsOk);
}