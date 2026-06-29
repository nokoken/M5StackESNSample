#include "SerialStream.hpp"

#include <Arduino.h>
#include <ESP32Servo.h>
#include <iostream>
#include <cmath>

constexpr int SERVO_PIN = 21;

// 連続回転サーボの指令値。
// 個体差があるので調整してください。
constexpr int SERVO_STOP = 90;
constexpr int SERVO_CLOCKWISE = 110;
constexpr int SERVO_COUNTER_CLOCKWISE = 70;

// ESN設定
constexpr int INPUT_SIZE = 3;
constexpr int RESERVOIR_SIZE = 40;
constexpr int FEATURE_SIZE = RESERVOIR_SIZE + INPUT_SIZE;

constexpr float LEAK_RATE = 0.20f;
constexpr float INPUT_SCALE = 0.80f;
constexpr float RESERVOIR_SCALE = 0.90f;
constexpr float LEARNING_RATE = 0.003f;

// 1方向へ進む教師ステップ数
constexpr int TEACHER_TURN_STEPS = 150;

// 学習させる往復回数
constexpr int TRAINING_CYCLES = 20;

// 推論時に反転する基準
constexpr float REVERSE_THRESHOLD = 0.92f;

// 安全装置。
// 学習がうまくいかなくても、ここで強制反転する。
constexpr int SAFETY_MAX_STEPS = 230;

constexpr int LOOP_DELAY_MS = 20;

Servo servo;
SerialStreamBuf serialBuffer;

float inputWeights[RESERVOIR_SIZE][INPUT_SIZE];
float reservoirWeights[RESERVOIR_SIZE][RESERVOIR_SIZE];
float outputWeights[FEATURE_SIZE];

float reservoirState[RESERVOIR_SIZE];

int direction = 1;
bool switchPulse = true;

int teacherStep = 0;
int trainingCycle = 0;
int autonomousStep = 0;

bool training = true;

/**
 * minValue以上maxValue未満の乱数を返す。
 */
float randomFloat(float minValue, float maxValue)
{
    const float normalized =
        static_cast<float>(random(0, 100000)) / 100000.0f;

    return minValue + normalized * (maxValue - minValue);
}

/**
 * ESNの重みと内部状態を初期化する。
 */
void initializeESN()
{
    for (int i = 0; i < RESERVOIR_SIZE; ++i) {
        reservoirState[i] = 0.0f;

        for (int j = 0; j < INPUT_SIZE; ++j) {
            inputWeights[i][j] =
                randomFloat(-INPUT_SCALE, INPUT_SCALE);
        }

        float rowSum = 0.0f;

        for (int j = 0; j < RESERVOIR_SIZE; ++j) {
            // 疎なリザバーにする
            if (random(0, 100) < 15) {
                reservoirWeights[i][j] =
                    randomFloat(-1.0f, 1.0f);
            } else {
                reservoirWeights[i][j] = 0.0f;
            }

            rowSum += fabsf(reservoirWeights[i][j]);
        }

        // 各行の重みが大きくなりすぎないように調整
        if (rowSum > 0.0f) {
            const float scale = RESERVOIR_SCALE / rowSum;

            for (int j = 0; j < RESERVOIR_SIZE; ++j) {
                reservoirWeights[i][j] *= scale;
            }
        }
    }

    for (int i = 0; i < FEATURE_SIZE; ++i) {
        outputWeights[i] = 0.0f;
    }
}

/**
 * 入力値を作る。
 *
 * input[0]：回転方向
 * input[1]：反転直後だけ1になるパルス
 * input[2]：バイアス
 */
void makeInput(float input[INPUT_SIZE])
{
    input[0] = static_cast<float>(direction);
    input[1] = switchPulse ? 1.0f : 0.0f;
    input[2] = 1.0f;
}

/**
 * リザバー状態を1ステップ更新する。
 */
void updateReservoir(const float input[INPUT_SIZE])
{
    float nextState[RESERVOIR_SIZE];

    for (int i = 0; i < RESERVOIR_SIZE; ++i) {
        float sum = 0.0f;

        for (int j = 0; j < INPUT_SIZE; ++j) {
            sum += inputWeights[i][j] * input[j];
        }

        for (int j = 0; j < RESERVOIR_SIZE; ++j) {
            sum += reservoirWeights[i][j] * reservoirState[j];
        }

        const float activated = tanhf(sum);

        nextState[i] =
            (1.0f - LEAK_RATE) * reservoirState[i]
            + LEAK_RATE * activated;
    }

    for (int i = 0; i < RESERVOIR_SIZE; ++i) {
        reservoirState[i] = nextState[i];
    }
}

/**
 * 出力層へ渡す特徴量を作る。
 */
void makeFeatures(
    const float input[INPUT_SIZE],
    float features[FEATURE_SIZE]
)
{
    for (int i = 0; i < RESERVOIR_SIZE; ++i) {
        features[i] = reservoirState[i];
    }

    for (int i = 0; i < INPUT_SIZE; ++i) {
        features[RESERVOIR_SIZE + i] = input[i];
    }
}

/**
 * ESNの出力を計算する。
 */
float calculateOutput(const float features[FEATURE_SIZE])
{
    float sum = 0.0f;

    for (int i = 0; i < FEATURE_SIZE; ++i) {
        sum += outputWeights[i] * features[i];
    }

    // 出力を0～1へ変換
    return 1.0f / (1.0f + expf(-sum));
}

/**
 * 出力層だけをオンライン学習する。
 */
void trainOutput(
    const float features[FEATURE_SIZE],
    float prediction,
    float teacher
)
{
    const float error = teacher - prediction;

    // シグモイドの微分
    const float derivative =
        prediction * (1.0f - prediction);

    for (int i = 0; i < FEATURE_SIZE; ++i) {
        outputWeights[i] +=
            LEARNING_RATE
            * error
            * derivative
            * features[i];
    }
}

/**
 * サーボへ現在方向の指令を送る。
 */
void driveServo()
{
    if (direction > 0) {
        servo.write(SERVO_CLOCKWISE);
    } else {
        servo.write(SERVO_COUNTER_CLOCKWISE);
    }
}

/**
 * 回転方向を反転する。
 */
void reverseDirection()
{
    direction *= -1;
    switchPulse = true;
    autonomousStep = 0;

    driveServo();

    std::cout
        << "reverse, new direction="
        << direction
        << std::endl;
}

/**
 * 教師動作による学習処理。
 */
void trainingStep(
    const float features[FEATURE_SIZE],
    float prediction
)
{
    const float teacherProgress =
        static_cast<float>(teacherStep)
        / static_cast<float>(TEACHER_TURN_STEPS);

    trainOutput(
        features,
        prediction,
        teacherProgress
    );

    ++teacherStep;

    if (teacherStep >= TEACHER_TURN_STEPS) {
        teacherStep = 0;
        direction *= -1;
        switchPulse = true;

        driveServo();

        // 左右の移動を1回ずつ行ったら1往復
        if (direction > 0) {
            ++trainingCycle;

            std::cout
                << "training cycle="
                << trainingCycle
                << "/"
                << TRAINING_CYCLES
                << std::endl;
        }
    }

    if (trainingCycle >= TRAINING_CYCLES) {
        training = false;
        autonomousStep = 0;
        switchPulse = true;

        std::cout
            << "training completed"
            << std::endl;
    }
}

/**
 * ESNの予測による自律制御。
 */
void autonomousStepControl(float prediction)
{
    ++autonomousStep;

    if (prediction >= REVERSE_THRESHOLD) {
        std::cout
            << "ESN predicted limit, prediction="
            << prediction
            << std::endl;

        reverseDirection();
        return;
    }

    // 学習失敗時の安全装置
    if (autonomousStep >= SAFETY_MAX_STEPS) {
        std::cout
            << "safety reverse"
            << std::endl;

        reverseDirection();
    }
}

void setup()
{
    Serial.begin(115200);
    delay(500);

    std::cout.rdbuf(&serialBuffer);

    randomSeed(esp_random());

    // 一般的なサーボは50Hz
    servo.setPeriodHertz(50);
    servo.attach(SERVO_PIN, 500, 2400);

    initializeESN();

    direction = 1;
    switchPulse = true;

    driveServo();

    std::cout
        << "ESN servo training start"
        << std::endl;
}

void loop()
{
    float input[INPUT_SIZE];
    makeInput(input);

    updateReservoir(input);

    float features[FEATURE_SIZE];
    makeFeatures(input, features);

    const float prediction =
        calculateOutput(features);

    if (training) {
        trainingStep(features, prediction);
    } else {
        autonomousStepControl(prediction);
    }

    static int printCounter = 0;
    ++printCounter;

    if (printCounter >= 10) {
        printCounter = 0;

        std::cout
            << (training ? "TRAIN" : "RUN")
            << ", direction="
            << direction
            << ", prediction="
            << prediction
            << std::endl;
    }

    // 反転パルスは1ステップだけ
    switchPulse = false;

    delay(LOOP_DELAY_MS);
}