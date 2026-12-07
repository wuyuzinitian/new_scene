#include <pinocchio/fwd.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <eigenpy/eigenpy.hpp>
#include <boost/python.hpp>
#include <stdexcept>

Eigen::MatrixXd inverse_dynamics_batch(
    const pinocchio::Model &model, const pinocchio::Model &base_model,
    const Eigen::MatrixXd &positions, const Eigen::MatrixXd &velocities,
    const Eigen::MatrixXd &accelerations, const Eigen::VectorXd &armature,
    bool robot_gravity_enabled) {
  const Eigen::Index count = positions.rows();
  if (model.nq != model.nv || base_model.nq != model.nq ||
      base_model.nv != model.nv || positions.cols() != model.nq ||
      velocities.rows() != count || accelerations.rows() != count ||
      velocities.cols() != model.nv || accelerations.cols() != model.nv ||
      armature.size() != model.nv) {
    throw std::invalid_argument("Invalid inverse-dynamics batch dimensions");
  }
  pinocchio::Data data(model), base_data(base_model);
  Eigen::VectorXd q(model.nq), velocity(model.nv), acceleration(model.nv);
  Eigen::MatrixXd torques(count, model.nv);
  for (Eigen::Index i = 0; i < count; ++i) {
    q = positions.row(i).transpose();
    velocity = velocities.row(i).transpose();
    acceleration = accelerations.row(i).transpose();
    pinocchio::rnea(model, data, q, velocity, acceleration);
    torques.row(i) = data.tau.transpose();
    torques.row(i).array() += (armature.array() * acceleration.array()).transpose();
    if (!robot_gravity_enabled) {
      pinocchio::computeGeneralizedGravity(base_model, base_data, q);
      torques.row(i) -= base_data.g.transpose();
    }
  }
  return torques;
}

BOOST_PYTHON_MODULE(_piper_dynamics_batch) {
  eigenpy::enableEigenPy();
  boost::python::def("inverse_dynamics_batch", &inverse_dynamics_batch);
}
