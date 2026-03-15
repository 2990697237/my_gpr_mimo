#ifndef FMUD_MYGPRMIMO_H
#define FMUD_MYGPRMIMO_H
#include <QList>
#include <QTime>
#include <qdebug.h>
#include <QtMath>
#include "DigTwinEngineBase/fmud_Base.h"
#include <vector>
#include <Eigen/Dense> // 必须包含 Eigen 用于矩阵运算
using namespace Eigen;

class fmud_GPRPredictor : public fmud_Base
{
public:
    fmud_GPRPredictor();
    ~fmud_GPRPredictor() override = default;

private:
    // --- 1. 必须重写的虚函数 (用于接入系统) ---
    void InitFixSignalList_V() override;  // 注册 u, v, r 输入及 x, y, theta 输出端口
    void InitFixParamSet_V() override;    // 注册 ARD 长度尺度及文件路径参数
    void LinkDataInput_V() override;      // 获取实时速度数据并同步 UI 参数
    void SimuStepOn_V(double dtIn) override; // 执行 MIMO GPR 耦合预测算法
    void LinkDataOutput_V() override;     // 推送预测坐标和航向角结果

    // --- 2. 内部逻辑函数 ---
    // 从 CSV 加载 [u, v, r] -> [delta_x, delta_y, delta_theta] 训练集
    void LoadAndTrainFromFile(const std::string& filePath);

    // 多维 ARD 核函数：处理不同量纲输入的权重关系
    double ComputeARDKernel(const VectorXd& v1, const VectorXd& v2);

    // MIMO 预测：一次性解出多个输出维度的均值
    double PredictMIMO(const VectorXd& currentState, const VectorXd& alphaWeights);

private:
    // --- 3. 成员变量 ---
    // 实时输入缓存 (输入空间: 速度)
    double m_in_u; // 纵向速度
    double m_in_v; // 横向速度
    double m_in_r; // 转向速率

    // 实时输出缓存 (输出空间: 位置与姿态)
    double m_pred_x;
    double m_pred_y;
    double m_pred_theta;
    double m_pred_var;   // 预测置信度 (方差)

    // GPR 超参数 (ARD 结构)
    double m_sigma_f;      // 信号方差
    double m_sigma_n;      // 观测噪声方差
    double m_l_u;          // u 的长度尺度
    double m_l_v;          // v 的长度尺度
    double m_l_r;          // r 的长度尺度

    // 文件与训练状态
    std::string m_csv_path;
    bool m_is_trained;     // 标记模型是否加载完成
    int  m_max_samples;    // 限制训练矩阵大小以防计算卡死

    // --- 4. Eigen 矩阵存储 (算法核心) ---
    // 训练样本输入矩阵 (3 x N)
    MatrixXd m_TrainInputs;

    // 三个独立的权重向量 (共享同一个 K 矩阵)
    VectorXd m_Alpha_X;
    VectorXd m_Alpha_Y;
    VectorXd m_Alpha_Theta;

    // K 矩阵的 LLT 分解结果，缓存以实现实时预测
    LLT<MatrixXd> m_llt_K;
};

#endif // FMUD_GPRPREDICTOR_H
