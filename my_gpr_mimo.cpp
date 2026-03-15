#include "my_gpr_mimo.h"
#include <QFile>
#include <QTextStream>
#include <QStringList>
#include <cmath>
#include <limits>

fmud_GPRPredictor::fmud_GPRPredictor()
{
    // 初始化成员变量
    m_in_u = 0.0; m_in_v = 0.0; m_in_r = 0.0;
    m_pred_x = 0.0; m_pred_y = 0.0; m_pred_theta = 0.0;
    m_pred_var = 0.0;

    // 默认超参数设定
    m_sigma_f = 1.0;
    m_sigma_n = 0.01;
    m_l_u = 5.0;
    m_l_v = 5.0;
    m_l_r = 1.0;  // 转向速率量级通常较小，尺度设小以增强灵敏度

    m_csv_path = "";
    m_is_trained = false;
    m_max_samples = 500; // 限制样本数，确保实时性
}

// ---------------------------------------------------------
// 1. 注册接口
// ---------------------------------------------------------
void fmud_GPRPredictor::InitFixSignalList_V()
{
    double dt = tGlob_SysConfigParamAll.tGlobSimuStep;

    // 输入端口：速度矢量 [u, v, r]
    tInputSignalListFixed.InsertSingal_Double(-1, "In_u", "u_vel", dt);
    tInputSignalListFixed.InsertSingal_Double(-1, "In_v", "v_vel", dt);
    tInputSignalListFixed.InsertSingal_Double(-1, "In_r", "r_rate", dt);

    // 输出端口：预测的位置 [x, y] 与 航向角 [theta]
    tOutputSignalListFixed.InsertSingal_Double(-1, "Pred_X", "pred_x", dt);
    tOutputSignalListFixed.InsertSingal_Double(-1, "Pred_Y", "pred_y", dt);
    tOutputSignalListFixed.InsertSingal_Double(-1, "Pred_Theta", "pred_theta", dt);
    tOutputSignalListFixed.InsertSingal_Double(-1, "Pred_Var", "pred_var", dt);
}

// ---------------------------------------------------------
// 2. 注册参数
// ---------------------------------------------------------
void fmud_GPRPredictor::InitFixParamSet_V()
{
    tSetParamList.InsertParam_String("训练文件路径", "", "加载配置");
    tSetParamList.InsertParam_Int("最大样本数", m_max_samples, "加载配置");

    tSetParamList.InsertParam_Double("ARD尺度_u", m_l_u, "超参数");
    tSetParamList.InsertParam_Double("ARD尺度_v", m_l_v, "超参数");
    tSetParamList.InsertParam_Double("ARD尺度_r", m_l_r, "超参数");
    tSetParamList.InsertParam_Double("信号方差", m_sigma_f, "超参数");
    tSetParamList.InsertParam_Double("噪声方差", m_sigma_n, "超参数");
}

// ---------------------------------------------------------
// 3. 读取数据与同步
// ---------------------------------------------------------
void fmud_GPRPredictor::LinkDataInput_V()
{
    // 获取实时速度
    tInputSignalListFixed.GetSignalDouble_BySimpleName(m_in_u, "u_vel");
    tInputSignalListFixed.GetSignalDouble_BySimpleName(m_in_v, "v_vel");
    tInputSignalListFixed.GetSignalDouble_BySimpleName(m_in_r, "r_rate");

    // 获取路径参数
    std::string path = tSetParamList.GetParam_String("训练文件路径", "加载配置").toStdString();

    // 触发训练逻辑：如果路径变更且文件存在
    if (path != m_csv_path && !path.empty()) {
        m_csv_path = path;
        LoadAndTrainFromFile(m_csv_path);
    }

    // 同步超参数
    m_l_u = tSetParamList.GetParam_Double("ARD尺度_u", "超参数");
    m_l_v = tSetParamList.GetParam_Double("ARD尺度_v", "超参数");
    m_l_r = tSetParamList.GetParam_Double("ARD尺度_r", "超参数");
    m_sigma_n = tSetParamList.GetParam_Double("噪声方差", "超参数");
}

// ---------------------------------------------------------
// 4. 核心计算
// ---------------------------------------------------------
void fmud_GPRPredictor::SimuStepOn_V(double dtIn)
{
    if (!m_is_trained) {
        // 模型未就绪输出 NaN，避免在示波器产生 0 值下跌
        m_pred_x = std::numeric_limits<double>::quiet_NaN();
        m_pred_y = std::numeric_limits<double>::quiet_NaN();
        m_pred_theta = std::numeric_limits<double>::quiet_NaN();
        return;
    }

    VectorXd currentState(3);
    currentState << m_in_u, m_in_v, m_in_r;

    // 耦合预测
    m_pred_x = PredictMIMO(currentState, m_Alpha_X);
    m_pred_y = PredictMIMO(currentState, m_Alpha_Y);
    m_pred_theta = PredictMIMO(currentState, m_Alpha_Theta);

    // 计算预测方差 (不确定性)
    int N = m_TrainInputs.cols();
    VectorXd k_star(N);
    for (int i = 0; i < N; ++i) {
        k_star(i) = ComputeARDKernel(currentState, m_TrainInputs.col(i));
    }

    // 利用已缓存的 LLT 分解快速求出方差
    VectorXd v = m_llt_K.matrixL().solve(k_star);
    double k_ss = ComputeARDKernel(currentState, currentState);
    m_pred_var = k_ss - v.squaredNorm();
}

// ---------------------------------------------------------
// 5. 内部算法实现
// ---------------------------------------------------------

double fmud_GPRPredictor::ComputeARDKernel(const VectorXd& v1, const VectorXd& v2)
{
    // ARD 核函数：每一维分量除以独立的长度尺度
    double du = (v1(0) - v2(0)) / m_l_u;
    double dv = (v1(1) - v2(1)) / m_l_v;
    double dr = (v1(2) - v2(2)) / m_l_r;

    double dist_sq = du*du + dv*dv + dr*dr;
    return (m_sigma_f * m_sigma_f) * std::exp(-0.5 * dist_sq);
}

void fmud_GPRPredictor::LoadAndTrainFromFile(const std::string& filePath)
{
    QFile file(QString::fromStdString(filePath));
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        m_is_trained = false;
        return;
    }

    std::vector<VectorXd> train_x;
    std::vector<double> target_px, target_py, target_pt;

    QTextStream in(&file);
    bool headerSkipped = false;
    int count = 0;

    while (!in.atEnd() && count < m_max_samples) {
        QString line = in.readLine();
        if (!headerSkipped) { headerSkipped = true; continue; }

        QStringList fields = line.split(",");
        if (fields.size() < 6) continue; // 格式: u, v, r, x, y, theta

        VectorXd input(3);
        input << fields[0].toDouble(), fields[1].toDouble(), fields[2].toDouble();
        train_x.push_back(input);

        target_px.push_back(fields[3].toDouble());
        target_py.push_back(fields[4].toDouble());
        target_pt.push_back(fields[5].toDouble());
        count++;
    }
    file.close();

    int N = train_x.size();
    if (N == 0) return;

    // 转换为矩阵存储
    m_TrainInputs.resize(3, N);
    MatrixXd K(N, N);

    for (int i = 0; i < N; ++i) {
        m_TrainInputs.col(i) = train_x[i];
        for (int j = 0; j < N; ++j) {
            K(i, j) = ComputeARDKernel(train_x[i], train_x[j]);
            if (i == j) K(i, j) += m_sigma_n * m_sigma_n;
        }
    }

    // 核心：执行 Cholesky 分解并缓存权重
    m_llt_K.compute(K);
    m_Alpha_X = m_llt_K.solve(Map<const VectorXd>(target_px.data(), N));
    m_Alpha_Y = m_llt_K.solve(Map<const VectorXd>(target_py.data(), N));
    m_Alpha_Theta = m_llt_K.solve(Map<const VectorXd>(target_pt.data(), N));

    m_is_trained = true;
}

double fmud_GPRPredictor::PredictMIMO(const VectorXd& currentState, const VectorXd& alphaWeights)
{
    int N = m_TrainInputs.cols();
    VectorXd k_star(N);
    for (int i = 0; i < N; ++i) {
        k_star(i) = ComputeARDKernel(currentState, m_TrainInputs.col(i));
    }
    return k_star.dot(alphaWeights); // 预测均值计算
}

// ---------------------------------------------------------
// 6. 输出结果
// ---------------------------------------------------------
void fmud_GPRPredictor::LinkDataOutput_V()
{
    tOutputSignalListFixed.PushSingalDouble_BySimpleName("pred_x", m_pred_x, tAbsSimuTimeSec_fmud);
    tOutputSignalListFixed.PushSingalDouble_BySimpleName("pred_y", m_pred_y, tAbsSimuTimeSec_fmud);
    tOutputSignalListFixed.PushSingalDouble_BySimpleName("pred_theta", m_pred_theta, tAbsSimuTimeSec_fmud);
    tOutputSignalListFixed.PushSingalDouble_BySimpleName("pred_var", m_pred_var, tAbsSimuTimeSec_fmud);
}
