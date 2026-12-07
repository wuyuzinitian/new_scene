#define IKFAST_NO_MAIN
#define IKFAST_CLIBRARY
#define IKFAST_NAMESPACE piper_ikfast_generated

#include "piper_ikfast_solver.cpp"

#include <algorithm>
#include <cstdint>
#include <signal.h>
#include <string>
#include <sys/prctl.h>
#include <unistd.h>
#include <vector>
#include <array>
#include <Eigen/Geometry>
#include <Eigen/QR>

namespace solver = piper_ikfast_generated;

namespace {

constexpr std::uint32_t kMagic = 0x50494b31;
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kShutdown = 0;
constexpr std::uint32_t kForward = 1;
constexpr std::uint32_t kInverseBatch = 2;
constexpr std::uint32_t kMetadata = 3;

bool ReadExact(void* destination, std::size_t size) {
  auto* output = static_cast<unsigned char*>(destination);
  while (size > 0) {
    const ssize_t count = read(STDIN_FILENO, output, size);
    if (count <= 0) {
      return false;
    }
    output += count;
    size -= static_cast<std::size_t>(count);
  }
  return true;
}

bool WriteExact(const void* source, std::size_t size) {
  const auto* input = static_cast<const unsigned char*>(source);
  while (size > 0) {
    const ssize_t count = write(STDOUT_FILENO, input, size);
    if (count <= 0) {
      return false;
    }
    input += count;
    size -= static_cast<std::size_t>(count);
  }
  return true;
}

template <typename T>
bool ReadValue(T* value) {
  return ReadExact(value, sizeof(T));
}

template <typename T>
bool WriteValue(const T& value) {
  return WriteExact(&value, sizeof(T));
}

bool WriteResponse(std::int32_t status) {
  return WriteValue(kMagic) && WriteValue(status);
}

using Vector6 = Eigen::Matrix<double,6,1>;
using Matrix6 = Eigen::Matrix<double,6,6>;

void ExactFk(const double* raw, double* translation, double* rotation,
             Matrix6* jacobian=nullptr) {
  static const auto origins=[] {
    std::array<Eigen::Isometry3d,6> out;
    for(int i=0;i<6;++i) {
      out[i]=Eigen::Isometry3d::Identity();
      out[i].translation()=Eigen::Vector3d(kExactOrigins[i][0],kExactOrigins[i][1],kExactOrigins[i][2]);
      out[i].linear()=(Eigen::AngleAxisd(kExactOrigins[i][5],Eigen::Vector3d::UnitZ())*
          Eigen::AngleAxisd(kExactOrigins[i][4],Eigen::Vector3d::UnitY())*
          Eigen::AngleAxisd(kExactOrigins[i][3],Eigen::Vector3d::UnitX())).toRotationMatrix();
    }
    return out;
  }();
  Eigen::Isometry3d pose=Eigen::Isometry3d::Identity();
  pose.translation().z()=kExactMount;
  std::array<Eigen::Vector3d,6> axes,centers;
  for(int i=0;i<6;++i) {
    pose=pose*origins[i];axes[i]=pose.linear().col(2);centers[i]=pose.translation();
    pose.rotate(Eigen::AngleAxisd(raw[i]-kExactOffsets[i],Eigen::Vector3d::UnitZ()));
  }
  pose.rotate(Eigen::AngleAxisd(-std::acos(-1.)/2.,Eigen::Vector3d::UnitY()));
  pose.translate(Eigen::Vector3d(.1,0,0));
  for(int i=0;i<3;++i) {
    translation[i]=pose.translation()[i];
    for(int j=0;j<3;++j) rotation[3*i+j]=pose.linear()(i,j);
  }
  if(jacobian) for(int i=0;i<6;++i) {
    jacobian->block<3,1>(0,i)=axes[i].cross(pose.translation()-centers[i]);
    jacobian->block<3,1>(3,i)=axes[i];
  }
}

// IKFast supplies every seed. This bounded local correction accounts for the
// physical 88.259um wrist offset, without replacing the analytic solver.
bool CorrectExact(const double* target_p,const double* target_r,double* joints) {
  Eigen::Vector3d target(target_p[0],target_p[1],target_p[2]);
  Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> desired(target_r);
  for(int iteration=0;iteration<40;++iteration) {
    double p[3],r[9];Matrix6 jacobian;ExactFk(joints,p,r,&jacobian);
    Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> actual(r);
    Vector6 error;error.head<3>()=target-Eigen::Vector3d(p[0],p[1],p[2]);
    error.tail<3>()=.5*(actual.col(0).cross(desired.col(0))+
        actual.col(1).cross(desired.col(1))+actual.col(2).cross(desired.col(2)));
    if(error.head<3>().norm()<1e-9 && (actual-desired).norm()<1e-9) return true;
    Vector6 delta=jacobian.colPivHouseholderQr().solve(error);
    if(!delta.allFinite()) return false;
    const double scale=std::min(1.,.05/std::max(1e-12,delta.cwiseAbs().maxCoeff()));
    for(int i=0;i<6;++i) joints[i]+=scale*delta[i];
  }
  return false;
}

bool WithinExactLimits(const double* raw) {
  const double period=2.*std::acos(-1.);
  for(int i=0;i<6;++i) {
    double value=raw[i]-kExactOffsets[i];bool inside=false;
    const int center=static_cast<int>(std::round(-value/period));
    for(int j=center-2;j<=center+2;++j)
      inside=inside || (value+period*j>=kExactLimits[i][0]-1e-9 &&
                         value+period*j<=kExactLimits[i][1]+1e-9);
    if(!inside) return false;
  }
  return true;
}

bool HandleForward() {
  double joints[6];
  double translation[3];
  double rotation[9];
  if (!ReadExact(joints, sizeof(joints))) {
    return false;
  }
  ExactFk(joints, translation, rotation);
  return WriteResponse(0) && WriteExact(translation, sizeof(translation)) &&
         WriteExact(rotation, sizeof(rotation));
}

bool HandleInverseBatch(std::uint32_t target_count) {
  std::uint32_t maximum_solutions = 0;
  if (!ReadValue(&maximum_solutions) || target_count == 0 ||
      target_count > 4096 || maximum_solutions == 0 ||
      maximum_solutions > 128) {
    return WriteResponse(-1);
  }
  std::vector<double> poses(static_cast<std::size_t>(target_count) * 12);
  if (!ReadExact(poses.data(), poses.size() * sizeof(double))) {
    return false;
  }

  std::vector<std::vector<double>> outputs(target_count);
  std::vector<std::uint32_t> counts(target_count, 0);
  for (std::uint32_t target_index = 0; target_index < target_count;
       ++target_index) {
    const double* translation = poses.data() + target_index * 12;
    const double* rotation = translation + 3;
    auto& output = outputs[target_index];
    output.reserve(maximum_solutions * 6);
    std::vector<solver::IkReal> values(solver::GetNumJoints());
    bool bounded=false;
    auto add_seeds=[&](const double* seed_translation) {
      ikfast::IkSolutionList<solver::IkReal> solutions;
      solver::ComputeIk(seed_translation,rotation,nullptr,solutions);
      for(std::size_t k=0;k<solutions.GetNumSolutions() && output.size()/6<maximum_solutions;++k) {
        const auto& solution=solutions.GetSolution(k);
        std::vector<solver::IkReal> free_values(solution.GetFree().size(),0.);
        solution.GetSolution(values.data(),free_values.empty()?nullptr:free_values.data());
        if(!CorrectExact(translation,rotation,values.data())) continue;
        bool duplicate=false;
        for(std::size_t n=0;n<output.size();n+=6) {
          double error=0.;
          for(int j=0;j<6;++j) error=std::max(error,std::abs(std::remainder(
              values[j]-output[n+j],2.*std::acos(-1.))));
          duplicate=duplicate || error<1e-7;
        }
        if(!duplicate) output.insert(output.end(),values.begin(),values.end());
        bounded=bounded || WithinExactLimits(values.data());
      }
    };
    add_seeds(translation);
    // A target just outside the rounded analytic model can still be inside the
    // physical workspace. Perturb ONLY seed generation; verify ORIGINAL target.
    if(!bounded) for(int axis=0;axis<3;++axis) for(double sign : {-1.,1.}) {
      double seed[3]={translation[0],translation[1],translation[2]};
      seed[axis]+=sign*.00011;add_seeds(seed);
    }
    if(!bounded) for(double x : {-1.,1.}) for(double y : {-1.,1.}) for(double z : {-1.,1.}) {
      const double radius=.00011/std::sqrt(3.);
      double seed[3]={translation[0]+x*radius,translation[1]+y*radius,translation[2]+z*radius};
      add_seeds(seed);
    }
    counts[target_index] = static_cast<std::uint32_t>(output.size() / 6);
  }

  if (!WriteResponse(0) || !WriteValue(target_count)) {
    return false;
  }
  for (std::uint32_t target_index = 0; target_index < target_count;
       ++target_index) {
    if (!WriteValue(counts[target_index]) ||
        !WriteExact(outputs[target_index].data(),
                    outputs[target_index].size() * sizeof(double))) {
      return false;
    }
  }
  return true;
}

bool HandleMetadata() {
  const std::uint32_t joint_count = solver::GetNumJoints();
  const std::uint32_t free_joint_count = solver::GetNumFreeParameters();
  const std::string hash=std::string(solver::GetKinematicsHash())+";exact_urdf:"+kExactSourceHash;
  const std::uint32_t hash_size = static_cast<std::uint32_t>(hash.size());
  return WriteResponse(0) && WriteValue(joint_count) &&
         WriteValue(free_joint_count) && WriteValue(hash_size) &&
         WriteExact(hash.data(), hash.size());
}

}  // namespace

int main() {
  const pid_t parent = getppid();
  prctl(PR_SET_PDEATHSIG, SIGTERM);
  if (getppid() != parent) {
    return 0;
  }

  while (true) {
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    std::uint32_t command = 0;
    std::uint32_t count = 0;
    if (!ReadValue(&magic)) {
      return 0;
    }
    if (!ReadValue(&version) || !ReadValue(&command) || !ReadValue(&count)) {
      return 1;
    }
    if (magic != kMagic || version != kVersion) {
      return 2;
    }
    try {
      if (command == kShutdown) {
        return 0;
      }
      if (command == kForward && !HandleForward()) {
        return 3;
      }
      if (command == kInverseBatch && !HandleInverseBatch(count)) {
        return 4;
      }
      if (command == kMetadata && !HandleMetadata()) {
        return 5;
      }
      if (command > kMetadata) {
        return 6;
      }
    } catch (...) {
      if (!WriteResponse(-2)) {
        return 7;
      }
    }
  }
}
