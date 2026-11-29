#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

TEST(Cli, DemoAndCrossProcess) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "smaug-cli-test";
  std::filesystem::create_directories(dir);
  const std::string cli = SMAUG_CLI_PATH;
  const std::string demo = cli + " demo --level 1 --backend cpu-sparse";
  EXPECT_EQ(std::system(demo.c_str()), 0);
  const auto pk = dir / "pk.bin";
  const auto sk = dir / "sk.bin";
  const auto ct = dir / "ct.bin";
  const auto ss1 = dir / "ss1.bin";
  const auto ss2 = dir / "ss2.bin";
  const std::string keygen =
      cli + " keygen --level 3 --backend cpu-dense --pk " + pk.string() + " --sk " + sk.string();
  const std::string encap = cli + " encapsulate --backend cpu-sparse --pk " + pk.string() + " --ct " + ct.string() +
                            " --ss " + ss1.string();
  const std::string decap = cli + " decapsulate --backend cpu-dense --pk " + pk.string() + " --sk " + sk.string() +
                            " --ct " + ct.string() + " --ss " + ss2.string();
  ASSERT_EQ(std::system(keygen.c_str()), 0);
  ASSERT_EQ(std::system(encap.c_str()), 0);
  ASSERT_EQ(std::system(decap.c_str()), 0);
  const auto size = std::filesystem::file_size(ss1);
  EXPECT_EQ(size, 32u);
  std::ifstream left(ss1, std::ios::binary);
  std::ifstream right(ss2, std::ios::binary);
  std::string a((std::istreambuf_iterator<char>(left)), {});
  std::string b((std::istreambuf_iterator<char>(right)), {});
  EXPECT_EQ(a, b);
  EXPECT_EQ(std::system((cli + " info").c_str()), 0);
  EXPECT_EQ(std::system((cli + " batch-demo --level 1 --backend cpu-sparse --batch 4").c_str()), 0);
}
