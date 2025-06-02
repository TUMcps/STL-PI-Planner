#include "stl_pi_planner_c.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <Eigen/Dense>
#include <iostream>
#include <cmath>
#include <vector>
#include <tuple>
#include <random>
#include <chrono>
#include <algorithm>
#include <omp.h>
#include <thread>
#include <cassert>


// Definitions for STLFormula
double STLFormula::robustness(const MatrixXd &y, int k) {
    return 0.0;
}

// Definitions for STLTree
STLTree::STLTree(std::string comb_type, std::vector<int> time_steps)
        : combination_type_(comb_type), time_steps_(time_steps) {}

void STLTree::addSubformula(std::shared_ptr <STLFormula> subformula) {
    subformula_list_.push_back(subformula);
}

double STLTree::robustness(const MatrixXd &y, int k) {
    bool has_valid_value = false;
    double result;

    if (combination_type_ == "and") {
        result = std::numeric_limits<double>::infinity();  // Initialize to positive infinity for min
        for (size_t i = 0; i < subformula_list_.size(); ++i) {
            int adjusted_time = k + time_steps_[i];

            if (adjusted_time < y.cols()) {
                double robustness_i = subformula_list_[i]->robustness(y, adjusted_time);

                if (!std::isnan(robustness_i)) {
                    result = std::min(result, robustness_i);
                    has_valid_value = true;
                }
            }
        }
    } else if (combination_type_ == "or") {
        result = -std::numeric_limits<double>::infinity();  // Initialize to negative infinity for max
        for (size_t i = 0; i < subformula_list_.size(); ++i) {
            int adjusted_time = k + time_steps_[i];

            if (adjusted_time < y.cols()) {
                double robustness_i = subformula_list_[i]->robustness(y, adjusted_time);

                if (!std::isnan(robustness_i)) {
                    result = std::max(result, robustness_i);
                    has_valid_value = true;
                }
            }
        }
    } else {
        // Handle other combination types if necessary
        return std::numeric_limits<double>::quiet_NaN();
    }

    // If we found at least one valid robustness value, return the result
    if (has_valid_value) {
        return result;
    } else {
        // If no valid robustness values were found, return NaN
        return std::numeric_limits<double>::quiet_NaN();
    }
}

// Definitions for LinearPredicate
LinearPredicate::LinearPredicate(const Eigen::VectorXd &a, const double b)
        : a_transpose_(a.transpose()), b_(b) {}

double LinearPredicate::robustness(const Eigen::MatrixXd &y, int k) {
    return a_transpose_.dot(y.col(k)) - b_;
}

// Definitions for DynamicLinearPredicate
DynamicLinearPredicate::DynamicLinearPredicate(const Eigen::MatrixXd &a, const Eigen::VectorXd &b)
        : a_transpose_(a.transpose()), b_(b) {}

double DynamicLinearPredicate::robustness(const Eigen::MatrixXd &y, int k) {
    return a_transpose_.row(k).dot(y.col(k)) - b_[k];
}

// Definitions for CirclePredicate
CirclePredicate::CirclePredicate(const double radius, const double center_x, const double center_y, bool negation)
        : radius_(radius), center_x_(center_x), center_y_(center_y), negation_(negation)
{
    negation ? factor_ = -1.0 : factor_ = 1.0;
}

double CirclePredicate::robustness(const Eigen::MatrixXd &y, int k) {
    return factor_ * (pow(radius_, 2) - pow(y.col(k)[0] - center_x_, 2) - pow(y.col(k)[1] - center_y_, 2));
}

// Definitions for DynamicCirclePredicate
DynamicCirclePredicate::DynamicCirclePredicate(const double radius, const MatrixXd& centers, bool negation)
        : radius_(radius), centers_(centers), negation_(negation)
{
    negation ? factor_ = -1.0 : factor_ = 1.0;
}

double DynamicCirclePredicate::robustness(const Eigen::MatrixXd &y, int k) {
    return factor_ * (pow(radius_, 2) - pow(y.col(k)[0] - centers_.row(k)[0], 2) - pow(y.col(k)[1] - centers_.row(k)[1], 2));
}

// Definitions for DynamicSystem
DynamicSystem::DynamicSystem(int x_dim, int u_dim, int y_dim)
        : x_dim_(x_dim), u_dim_(u_dim), y_dim_(y_dim) {}

VectorXd DynamicSystem::f(const VectorXd &x, const VectorXd &u) {
    return VectorXd::Zero(x_dim_);
}

VectorXd DynamicSystem::g(const VectorXd &x, const VectorXd &u) {
    return VectorXd::Zero(y_dim_);
}

int DynamicSystem::getXDim() const { return x_dim_; }

int DynamicSystem::getYDim() const { return y_dim_; }

int DynamicSystem::getUDim() const { return u_dim_; }

// Definitions for SingleIntegrator
SingleIntegrator::SingleIntegrator(double dt)
    : DynamicSystem(1, 1, 2), dt_(dt) {

    A_.resize(1, 1);
    A_ << 1;

    B_.resize(1, 1);
    B_ << dt ;

    C_.resize(2, 1);
    C_ << 1, 0;

    D_.resize(2, 1);
    D_ << 0, 1;
}

VectorXd SingleIntegrator::f(const VectorXd &x, const VectorXd &u) {
    return A_ * x + B_ * u;
}

VectorXd SingleIntegrator::g(const VectorXd &x, const VectorXd &u) {
    return C_ * x + D_ * u;
}

// Definitions for DoubleIntegrator
DoubleIntegrator::DoubleIntegrator(double dt)
    : DynamicSystem(2, 1, 3), dt_(dt) {

    A_.resize(2, 2);
    A_ << 1, dt, 0, 1;

    B_.resize(2, 1);
    B_ << 0.5 * dt * dt, dt;

    C_.resize(3, 2);
    C_ << 1, 0, 0, 1, 0, 0;

    D_.resize(3, 1);
    D_ << 0, 0, 1;
}

VectorXd DoubleIntegrator::f(const VectorXd &x, const VectorXd &u) {
    return A_ * x + B_ * u;
}

VectorXd DoubleIntegrator::g(const VectorXd &x, const VectorXd &u) {
    return C_ * x + D_ * u;
}

// Definitions for PointMass
PointMass::PointMass(double dt)
        : DynamicSystem(4, 2, 6), dt_(dt) {

    A_.resize(4, 4);
    A_ << 1, 0, dt, 0, 0, 1, 0, dt, 0, 0, 1, 0, 0, 0, 0, 1;

    B_.resize(4, 2);
    B_ << 0.5 * dt * dt, 0, 0, 0.5 * dt * dt, dt, 0, 0, dt;

    MatrixXd I = MatrixXd::Identity(2, 2);
    MatrixXd z = MatrixXd::Zero(2, 2);

    C_.resize(6, 4);
    C_ << I, z, z, I, z, z;

    D_.resize(6, 2);
    D_ << z, z, I;
}

VectorXd PointMass::f(const VectorXd &x, const VectorXd &u) {
    return A_ * x + B_ * u;
}

VectorXd PointMass::g(const VectorXd &x, const VectorXd &u) {
    return C_ * x + D_ * u;
}

// Definitions for Unicycle
Unicycle::Unicycle(double dt)
        : DynamicSystem(3, 2, 3), dt_(dt) {}

VectorXd Unicycle::f(const VectorXd &x, const VectorXd &u) {
    Eigen::VectorXd x_dot(3);
    x_dot[0] = u[0] * std::cos(x[2]); // v * cos(theta)
    x_dot[1] = u[0] * std::sin(x[2]); // v * sin(theta)
    x_dot[2] = u[1];                  // omega (angular velocity)
    return x + dt_ * x_dot;
}

VectorXd Unicycle::g(const VectorXd &x, const VectorXd &u) {
    return x;
}

// Definitions for Bicycle
Bicycle::Bicycle(double dt, double l_wb)
        : DynamicSystem(5, 2, 5), dt_(dt), l_wb_(l_wb) {}

VectorXd Bicycle::f(const VectorXd &x, const VectorXd &u) {
    Eigen::VectorXd x_dot(5);
    x_dot[0] = x[3] * std::cos(x[4]);
    x_dot[1] = x[3] * std::sin(x[4]);
    x_dot[2] = u[0];
    x_dot[3] = u[1];
    x_dot[4] = x[3]/l_wb_ * std::tan(x[2]);
    return x + dt_ * x_dot;
}

VectorXd Bicycle::g(const VectorXd &x, const VectorXd &u) {
    return x;
}

// Definitions for PI Solver
PISolver::PISolver(STLTree &spec, DynamicSystem &sys, const VectorXd &x0, int K, int n_samples, const MatrixXd &cov,
                       double lamb, double psi, int num_iterations, const MatrixXd &Q, const MatrixXd &P,
                       const MatrixXd &R, double gamma, std::string robustness_cost_fct, bool use_parallel,
                       bool pi_weighting, bool verbose)
        : spec_(spec), sys_(sys), x0_(x0), K_(K + 1), n_samples_(n_samples), cov_(cov), lamb_(lamb), psi_(psi),
          num_iterations(num_iterations), Q_(Q), P_(P), R_(R), gamma_(gamma), use_parallel_(use_parallel),
          pi_weighting_(pi_weighting), verbose_(verbose) {

    x_dim_ = sys_.getXDim();
    y_dim_ = sys_.getYDim();
    u_dim_ = sys_.getUDim();

    // Check if the matrix is diagonal using Eigen's built-in method
    assert(cov_.isDiagonal() && "The cov matrix must be diagonal! Arbitrary covariance matrix not supported yet.");

    // Check R = lamb * conv^-1
    assert(R_ == lamb_ * cov.inverse() && "R != lambda_init * cov_init^-1");

    // Select cost functions
    select_robustness_cost_function(robustness_cost_fct);

    // Enable dynamic adjustment of threads
    omp_set_dynamic(1);
}

void PISolver::select_robustness_cost_function(const std::string& cost_function) {
    if (cost_function == "max") {
        robustness_cost_fct_ = [this](const MatrixXd &y) { return this->maximize_robustness_cost(y); };
    } else if (cost_function == "viol") {
        robustness_cost_fct_ = [this](const MatrixXd &y) { return this->violation_robustness_cost(y); };
    } else {
        throw std::invalid_argument("robustness_cost_fct must be either 'max' or 'viol'");
    }
}

std::tuple<MatrixXd, MatrixXd, double, double, double, std::vector<MatrixXd>, std::vector<std::vector < MatrixXd>>, std::vector<int>> PISolver::solve() {
    // Initialize lists for recordings
    std::vector <MatrixXd> record_y_opt;
    std::vector <std::vector<MatrixXd>> record_y;
    std::vector<int> record_best_sample_idx;

    // Initialize input trajectory
    MatrixXd u(u_dim_, K_);
    u.setZero();

    // Initialize covariance and inverse temperature
    MatrixXd cov_curr = cov_;
    double lamb_curr = lamb_;

    // Start timer
    std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();

    // Perform the optimization for num_iterations
    for (int i = 0; i <= num_iterations; ++i) {
        if (verbose_) {
            std::cout << "Iteration: " << i << "/" << num_iterations << " ---------------------------" << std::endl;
        }

        // Execute step of the PI algorithm
        MatrixXd y_opt;
        std::vector <MatrixXd> y;
        int best_sample_idx;

        std::tie(u, y_opt, y, best_sample_idx) = pi_step(u, cov_curr, lamb_curr);

        // Scale covariance and lambda
        cov_curr *= psi_;
        lamb_curr *= psi_;

        // Record intermediate solutions
        record_y_opt.push_back(y_opt);
        //record_y.push_back(y);  // TODO: This gives memory problems for large n_samples_
        record_best_sample_idx.push_back(best_sample_idx);
    }

    // End timer
    std::chrono::high_resolution_clock::time_point end = std::chrono::high_resolution_clock::now();
    double solve_time = std::chrono::duration<double>(end - start).count();

    // Get optimal state and output trajectory
    MatrixXd x, y;
    std::tie(x, y) = forward_rollout(u);
    double rho = spec_.robustness(y, 0);
    double cost = calculate_cost(x, y, u);

    // Return results
    return std::make_tuple(x, u, rho, cost, solve_time, record_y_opt, record_y, record_best_sample_idx);
}

std::tuple<MatrixXd, MatrixXd, std::vector<MatrixXd>, int>
PISolver::pi_step(MatrixXd u, const MatrixXd &cov_curr, double lamb_curr) {
    std::vector <MatrixXd> eps(n_samples_, MatrixXd::Zero(u_dim_, K_));         // initialize epsilons
    std::vector <MatrixXd> u_samples(n_samples_, MatrixXd::Zero(u_dim_, K_));   // initialize u_samples
    std::vector <MatrixXd> x(n_samples_, MatrixXd::Zero(x_dim_, K_));           // initialize state trajectories
    std::vector <MatrixXd> y(n_samples_, MatrixXd::Zero(y_dim_, K_));           // initialize output trajectories
    VectorXd cost(n_samples_);                                                  // initialize path costs

    // An intermediate value saving computation time in cost calculation
    MatrixXd cov_curr_inv = cov_curr.inverse();
    std::vector <RowVectorXd> alpha;
    for (int k = 0; k < K_ - 1; ++k) {
        alpha.push_back(lamb_curr * u.col(k).transpose() * cov_curr_inv);
    }

    MatrixXd sqrt_cov_curr = cov_curr.array().sqrt();

#pragma omp parallel if(use_parallel_)
    {
        // Create a local generator for each thread
        std::mt19937 gen_local(std::random_device{}());
        std::normal_distribution<double> dist_local(0.0, 1.0);

#pragma omp for
        for (int n = 0; n < n_samples_; ++n) {
            // Generate random samples
            eps[n] = generateRandomScaledMatrix(dist_local, gen_local, sqrt_cov_curr);
            MatrixXd u_sample = u + eps[n];
            u_samples[n] = u_sample;

            // Get state and output trajectory
            std::tie(x[n], y[n]) = forward_rollout(u_sample);

            // Calculate cost
            cost[n] = calculate_path_cost(x[n], y[n], eps[n], alpha);
        };
    };

    // get trajectory with the lowest costs
    int best_sample_idx;
    cost.minCoeff(&best_sample_idx);
    double psi = cost(best_sample_idx);

    if (pi_weighting_) {
        // calculate weightings for each sample
        VectorXd costs_exp = (-(cost.array() - psi) / lamb_curr).exp();
        double eta = costs_exp.sum();
        VectorXd omega = costs_exp / eta;

        // Update u
        MatrixXd weighted_eps_sum = MatrixXd::Zero(u_dim_, K_);
        for (int n = 0; n < n_samples_; ++n) {
            weighted_eps_sum += omega[n] * eps[n];
        }
        u += weighted_eps_sum;

        // Get output trajectory
        MatrixXd y_opt;
        std::tie(std::ignore, y_opt) = forward_rollout(u);

        return std::make_tuple(u, y_opt, y, best_sample_idx);
    } else {
        MatrixXd y_opt;
        std::tie(std::ignore, y_opt) = forward_rollout(u_samples[best_sample_idx]);
        return std::make_tuple(u_samples[best_sample_idx], y_opt, y, best_sample_idx);
    }
}

Eigen::MatrixXd PISolver::generateRandomScaledMatrix(std::normal_distribution<double> &dist, std::mt19937 &gen,
                                                       const Eigen::MatrixXd &sqrt_cov) {
    Eigen::MatrixXd eps(u_dim_, K_);

    for (int n = 0; n < u_dim_; ++n) {
        for (int k = 0; k < K_; ++k) {
            eps(n, k) = dist(gen) * sqrt_cov(n, n);
        }
    }
    return eps;
}

std::tuple <MatrixXd, MatrixXd> PISolver::forward_rollout(const MatrixXd &u) {
    MatrixXd x(x_dim_, K_);
    MatrixXd y(y_dim_, K_);

    x.col(0) = x0_;
    for (int k = 0; k < K_ - 1; ++k) {
        x.col(k + 1) = sys_.f(x.col(k), u.col(k));
        y.col(k) = sys_.g(x.col(k), u.col(k));
    }

    y.col(K_ - 1) = sys_.g(x.col(K_ - 1), u.col(K_ - 1));

    return std::make_tuple(x, y);
}

double PISolver::state_cost(const VectorXd &x) {
    return 0.5 * x.transpose() * Q_ * x;
}

double PISolver::maximize_robustness_cost(const MatrixXd &y) {
    return spec_.robustness(y, 0);
}

double PISolver::violation_robustness_cost(const MatrixXd &y) {
    return std::min(spec_.robustness(y, 0), 0.0);
}

double PISolver::terminal_cost(const VectorXd &x) {
    Eigen::VectorXd P_vector = P_.reshaped();  // Flattens the matrix to a vector
    return P_vector.dot(x);
}

double PISolver::calculate_path_cost(const MatrixXd &x, const MatrixXd &y, const MatrixXd &eps,
                                       const std::vector <RowVectorXd> &alpha) {
    double cost = 0.0;
    for (int k = 0; k < K_ - 1; ++k) {
        cost += state_cost(x.col(k)) + (alpha[k] * eps.col(k)).sum(); // State cost
    }
    cost += terminal_cost(x.col(K_ - 1));       // Terminal cost
    cost += gamma_ * -robustness_cost_fct_(y);       // Robustness cost
    return cost;
}

double PISolver::calculate_cost(const MatrixXd &x, const MatrixXd &y, const MatrixXd &u) {
    double cost = 0.0;
    for (int k = 0; k < K_ - 1; ++k) {
        cost += state_cost(x.col(k)) + 0.5 * u.col(k).transpose() * R_ * u.col(k); // State cost
    }
    cost += terminal_cost(x.col(K_ - 1));            // Terminal cost
    cost += gamma_ * -robustness_cost_fct_(y);       // Robustness cost
    return cost;
}

// Definitions for RobCostFunction
RobCostFunction::RobCostFunction(STLTree &spec, DynamicSystem &sys, const VectorXd &x0, int K, const MatrixXd &Q,
                                 const MatrixXd &P, const MatrixXd &R, double gamma, std::string robustness_cost_fct,
                                 bool verbose)

        : spec_(spec), sys_(sys), x0_(x0), K_(K), Q_(Q), P_(P), R_(R), gamma_(gamma), verbose_(verbose) {

    x_dim_ = sys_.getXDim();
    y_dim_ = sys_.getYDim();
    u_dim_ = sys_.getUDim();

    // Select cost functions
    select_robustness_cost_function(robustness_cost_fct);
}


void RobCostFunction::select_robustness_cost_function(const std::string& cost_function) {
    if (cost_function == "max") {
        robustness_cost_fct_ = [this](const MatrixXd &y) { return this->maximize_robustness_cost(y); };
    } else if (cost_function == "viol") {
        robustness_cost_fct_ = [this](const MatrixXd &y) { return this->violation_robustness_cost(y); };
    } else {
        throw std::invalid_argument("robustness_cost_fct must be either 'max' or 'viol'");
    }
}

double RobCostFunction::evaluate(const VectorXd &u)
{
    Eigen::Map<const Eigen::Matrix<double, Dynamic, Dynamic, Eigen::RowMajor>> u_reshaped(u.data(), u_dim_, K_); //reshape
    return calculate_cost(u_reshaped);
}

std::tuple <MatrixXd, MatrixXd> RobCostFunction::forward_rollout(const MatrixXd &u) {
    MatrixXd x(x_dim_, K_);
    MatrixXd y(y_dim_, K_);

    x.col(0) = x0_;
    for (int k = 0; k < K_ - 1; ++k) {
        x.col(k + 1) = sys_.f(x.col(k), u.col(k));
        y.col(k) = sys_.g(x.col(k), u.col(k));
    }
    y.col(K_ - 1) = sys_.g(x.col(K_ - 1), u.col(K_ - 1));

    return std::make_tuple(x, y);
}

double RobCostFunction::state_cost(const VectorXd &x) {
    return 0.5 * x.transpose() * Q_ * x;
}

double RobCostFunction::maximize_robustness_cost(const MatrixXd &y) {
    return spec_.robustness(y, 0);
}

double RobCostFunction::violation_robustness_cost(const MatrixXd &y) {
    return std::min(spec_.robustness(y, 0), 0.0);
}

double RobCostFunction::terminal_cost(const VectorXd &x) {
    Eigen::VectorXd P_vector = P_.reshaped();  // Flattens the matrix to a vector
    return P_vector.dot(x);
}

double RobCostFunction::calculate_cost(const MatrixXd &u) {
    MatrixXd x, y;
    std::tie(x, y) = forward_rollout(u);

    double cost = 0.0;
    for (int k = 0; k < K_-1; ++k) {
        cost += state_cost(x.col(k)) + 0.5 * u.col(k).transpose() * R_ * u.col(k); // State cost
    }
    cost += terminal_cost(x.col(K_-1));             // Terminal cost
    cost += gamma_ * -robustness_cost_fct_(y);      // Robustness cost
    return cost;
}
