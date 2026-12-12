// Goofball's botpack launcher (Windows and Linux). The botpack ships one shared LibTorch in RLBot5/bots/torch-archive
// instead of every bot carrying its own, so this finds that folder, puts its lib/ first on the library search path (PATH
// on Windows, LD_LIBRARY_PATH on Linux) and starts the bot itself, 000-runtime/GoofballBot(.exe) next to this exe, with
// the same arguments and environment.
// - Windows: the bot is tied to this process (a job object), so closing one closes the other, and its exit code is
//   passed on.
// - Linux: this process becomes the bot (execv), so RLBot stops the bot when it stops this.

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#include <cerrno>
#include <cstring>
#endif

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifdef _WIN32

namespace {

bool IsTorchLib(const fs::path& lib) {
	std::error_code ec;
	return fs::exists(lib / L"torch_cpu.dll", ec);
}

// torch-archive\torch\lib in this folder or up to 5 above it, then %LOCALAPPDATA%\RLBot5\bots\torch-archive.
fs::path FindTorchLib(const fs::path& start) {
	fs::path dir = start;
	for (int level = 0; level <= 5 && !dir.empty(); level++) {
		const fs::path lib = dir / L"torch-archive" / L"torch" / L"lib";
		if (IsTorchLib(lib)) return lib;
		const fs::path parent = dir.parent_path();
		if (parent == dir) break;
		dir = parent;
	}
	wchar_t local[MAX_PATH];
	const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
	if (n > 0 && n < MAX_PATH) {
		const fs::path lib = fs::path(local) / L"RLBot5" / L"bots" / L"torch-archive" / L"torch" / L"lib";
		if (IsTorchLib(lib)) return lib;
	}
	return {};
}

fs::path ExeDir() {
	std::wstring buffer(MAX_PATH, L'\0');
	for (;;) {
		const DWORD n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
		if (n == 0) return fs::current_path();
		if (n < buffer.size()) {
			buffer.resize(n);
			return fs::path(buffer).parent_path();
		}
		buffer.resize(buffer.size() * 2);
	}
}

} // namespace

int wmain() {
	const fs::path dir = ExeDir();
	const fs::path core = dir / L"000-runtime" / L"GoofballBot.exe";
	if (!fs::exists(core)) {
		std::fwprintf(stderr, L"Goofball: the bot isn't at %ls.\n", core.c_str());
		return 1;
	}
	const fs::path torch = FindTorchLib(dir);
	if (torch.empty()) {
		std::fwprintf(stderr, L"Goofball: couldn't find RLBot's torch-archive (LibTorch). Install the botpack from RLBot.\n");
		return 1;
	}

	// LibTorch first on PATH, for the bot's DLL search.
	std::wstring path = torch.wstring();
	const DWORD length = GetEnvironmentVariableW(L"PATH", nullptr, 0);
	if (length > 0) {
		std::wstring old(length, L'\0');
		const DWORD got = GetEnvironmentVariableW(L"PATH", old.data(), length);
		old.resize(got);
		path += L";" + old;
	}
	SetEnvironmentVariableW(L"PATH", path.c_str());

	// The bot's command line: its own path, then whatever this one was given.
	std::wstring command = L"\"" + core.wstring() + L"\"";
	const wchar_t* line = GetCommandLineW();
	// Skip this exe's own path (quoted or not) in the command line.
	if (*line == L'"') {
		line++;
		while (*line && *line != L'"') line++;
		if (*line) line++;
	} else {
		while (*line && *line != L' ' && *line != L'\t') line++;
	}
	command += line;

	HANDLE job = CreateJobObjectW(nullptr, nullptr);
	if (job) {
		JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
		limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
		SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
	}

	STARTUPINFOW startup{};
	startup.cb = sizeof(startup);
	PROCESS_INFORMATION process{};
	const std::wstring workDir = core.parent_path().wstring();
	if (!CreateProcessW(core.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, workDir.c_str(),
	                    &startup, &process)) {
		std::fwprintf(stderr, L"Goofball: couldn't start the bot (error %lu).\n", GetLastError());
		return 1;
	}
	if (job) AssignProcessToJobObject(job, process.hProcess);
	ResumeThread(process.hThread);
	CloseHandle(process.hThread);
	WaitForSingleObject(process.hProcess, INFINITE);
	DWORD code = 1;
	GetExitCodeProcess(process.hProcess, &code);
	CloseHandle(process.hProcess);
	if (job) CloseHandle(job);
	return static_cast<int>(code);
}

#else

namespace {

bool IsTorchLib(const fs::path& lib) {
	std::error_code ec;
	return fs::exists(lib / "libtorch_cpu.so", ec);
}

// torch-archive/torch/lib in this folder or up to 5 above it, then $XDG_DATA_HOME (or ~/.local/share)/RLBot5/bots.
fs::path FindTorchLib(const fs::path& start) {
	fs::path dir = start;
	for (int level = 0; level <= 5 && !dir.empty(); level++) {
		const fs::path lib = dir / "torch-archive" / "torch" / "lib";
		if (IsTorchLib(lib)) return lib;
		const fs::path parent = dir.parent_path();
		if (parent == dir) break;
		dir = parent;
	}
	fs::path data;
	if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) data = xdg;
	else if (const char* home = std::getenv("HOME"); home && *home) data = fs::path(home) / ".local" / "share";
	if (!data.empty()) {
		const fs::path lib = data / "RLBot5" / "bots" / "torch-archive" / "torch" / "lib";
		if (IsTorchLib(lib)) return lib;
	}
	return {};
}

fs::path ExeDir(const char* argv0) {
	std::error_code ec;
	const fs::path self = fs::read_symlink("/proc/self/exe", ec);
	if (!ec) return self.parent_path();
	if (argv0) {
		const fs::path abs = fs::absolute(argv0, ec);
		if (!ec) return abs.parent_path();
	}
	return fs::current_path();
}

} // namespace

int main(int argc, char** argv) {
	const fs::path dir = ExeDir(argc > 0 ? argv[0] : nullptr);
	const fs::path core = dir / "000-runtime" / "GoofballBot";
	if (!fs::exists(core)) {
		std::fprintf(stderr, "Goofball: the bot isn't at %s.\n", core.c_str());
		return 1;
	}
	const fs::path torch = FindTorchLib(dir);
	if (torch.empty()) {
		std::fprintf(stderr, "Goofball: couldn't find RLBot's torch-archive (LibTorch). Install the botpack from RLBot.\n");
		return 1;
	}

	// LibTorch first on LD_LIBRARY_PATH, for the bot's library search.
	std::string path = torch.string();
	if (const char* old = std::getenv("LD_LIBRARY_PATH"); old && *old) path += std::string(":") + old;
	setenv("LD_LIBRARY_PATH", path.c_str(), 1);

	// Same working folder as on Windows (000-runtime), then become the bot with this one's arguments.
	std::error_code ec;
	fs::current_path(core.parent_path(), ec);
	std::string coreArg = core.string();
	std::vector<char*> args;
	args.push_back(coreArg.data());
	for (int i = 1; i < argc; i++) args.push_back(argv[i]);
	args.push_back(nullptr);
	execv(core.c_str(), args.data());
	std::fprintf(stderr, "Goofball: couldn't start the bot (%s).\n", std::strerror(errno));
	return 1;
}

#endif
