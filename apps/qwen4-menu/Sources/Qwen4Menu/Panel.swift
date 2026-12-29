// SPDX-License-Identifier: Apache-2.0
import ServiceManagement
import SwiftUI

struct Panel: View {
    let host: ModelHost
    @State private var port = ""
    @State private var copied: String?
    @State private var loginStatus = SMAppService.mainApp.status
    @State private var loginError: String?
    private let accent = Color.indigo

    var body: some View {
        VStack(alignment: .leading, spacing: 15) {
            HStack(spacing: 10) {
                Image(nsImage: NSApp.applicationIconImage)
                    .resizable().frame(width: 44, height: 44)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Qwen4").font(.system(size: 18, weight: .semibold))
                    Text("35B-A3B  ·  oQ4e").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                HStack(spacing: 6) {
                    Circle().fill(host.snapshot != nil ? Color.green : Color.secondary)
                        .frame(width: 7, height: 7)
                    Text(host.snapshot != nil ? "服务在线" : host.running ? "连接中" : "已停止")
                        .font(.caption)
                }
            }

            modelSection
            Divider()
            Group {
                VStack(alignment: .leading, spacing: 9) {
                    Text("内存模式").fontWeight(.medium)
                    HStack(spacing: 8) {
                        ForEach(Profile.allCases, id: \.self) { mode in
                            profileButton(mode)
                        }
                    }
                    .disabled(host.library.downloading || host.operation != nil || (host.running && host.snapshot == nil))
                    if let pending = host.pending {
                        HStack {
                            Text("请求结束后切换至" + pending.title)
                            Spacer()
                            Button("取消") { run(.change(host.profile)) }.buttonStyle(.link)
                        }.font(.caption)
                    }
                }

                Divider()

                if host.running || host.operation != nil {
                    HStack {
                        if host.operation != nil || host.snapshot?.modelsLoading ?? 0 > 0 {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: "cpu").font(.title3).foregroundStyle(accent)
                        }
                        VStack(alignment: .leading, spacing: 3) {
                            Text(host.status).fontWeight(.medium)
                            if let snapshot = host.snapshot, snapshot.loaded {
                                Text(String(format: "模型估算 %.2f GiB", Double(snapshot.modelMemoryUsed) / 1_073_741_824))
                                    .font(.caption).foregroundStyle(.secondary)
                                    .help("来自 oMLX，不含进程的全部开销")
                            } else {
                                Text("收到请求时自动装载").font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        .font(.callout)
                        Spacer()
                        let loaded = host.snapshot?.loaded == true
                        let interrupt = loaded && host.snapshot?.busy == true
                        Button(interrupt ? "中断并卸载" : loaded ? "卸载模型" : "装载模型") {
                            run(loaded ? .unload : .load)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(interrupt ? .red : loaded ? Color.secondary : accent)
                        .disabled(loaded ? !host.canUnload : host.snapshot == nil || host.blocked)
                        .help(loaded ? "立即中断当前请求并释放权重，保留服务" : "立即将模型装入统一内存")
                    }
                }

                if !host.running && host.operation == nil {
                    HStack {
                        Text("服务端口")
                        Spacer()
                        TextField("端口", text: $port)
                            .multilineTextAlignment(.trailing).frame(width: 70)
                            .onSubmit { host.changePort(port) }
                        Button("应用") { host.changePort(port) }
                            .disabled(port == String(host.service.port))
                    }
                }

                Button {
                    let address = host.service.address
                    NSPasteboard.general.clearContents()
                    if NSPasteboard.general.setString(address, forType: .string) { copied = address }
                } label: {
                    HStack {
                        Text(host.service.address).font(.system(size: 12, design: .monospaced))
                        Spacer()
                        Image(systemName: copied == host.service.address ? "checkmark" : "doc.on.doc")
                            .foregroundStyle(copied == nil ? accent : .green)
                    }
                    .padding(.horizontal, 11).frame(height: 36)
                    .background(.quaternary.opacity(0.6), in: RoundedRectangle(cornerRadius: 9))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("复制 OpenAI 兼容地址，含端口和 /v1")
                .accessibilityLabel("复制地址 \(host.service.address)")
                .task(id: copied) {
                    guard copied != nil else { return }
                    try? await Task.sleep(for: .seconds(1.5))
                    if !Task.isCancelled { copied = nil }
                }

                Toggle(isOn: Binding(
                    get: { loginStatus == .enabled },
                    set: setLoginItem
                )) {
                    Label("登录时启动", systemImage: "power")
                }
                .toggleStyle(.switch)
                .controlSize(.small)
                if loginStatus == .requiresApproval {
                    Button("在系统设置中允许登录时启动") {
                        SMAppService.openSystemSettingsLoginItems()
                    }.buttonStyle(.link)
                }
                if let loginError {
                    Text(loginError).font(.callout).foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }

            }
            .disabled(!host.library.ready && !host.running)
            if let warning = host.warning {
                Text(warning).foregroundStyle(.orange).font(.callout)
                    .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
            Divider()
            HStack {
                Button {
                    run(host.running ? .stop : .start)
                } label: {
                    Label(host.running ? "停止服务" : "启动服务", systemImage: host.running ? "stop.circle" : "play.circle")
                }
                .disabled(host.blocked || (!host.running && (host.library.downloading || !host.library.ready || port != String(host.service.port))))
                Spacer()
                Button("退出") { NSApp.terminate(nil) }
                    .keyboardShortcut("q").help("停止服务并退出 Qwen4 Menu")
            }
            .buttonStyle(.plain)
        }
        .frame(width: 304)
        .padding(18)
        .onAppear {
            if !host.running && host.operation == nil && !host.library.downloading {
                Task { await host.library.inspect() }
            }
            port = String(host.service.port)
            loginStatus = SMAppService.mainApp.status
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            loginStatus = SMAppService.mainApp.status
        }
        .task {
            while !Task.isCancelled {
                await host.refresh()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private var modelSection: some View {
        let library = host.library
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("模型管理").fontWeight(.medium)
                Spacer()
                if library.downloading {
                    ProgressView().controlSize(.small)
                    Button("取消") { library.cancel() }
                } else {
                    Button(library.complete ? "已下载" : "下载") {
                        Task { await library.inspect(download: true) }
                    }
                    .disabled(!library.canDownload || host.operation != nil || host.pending != nil)
                }
            }
            HStack {
                TextField("模型存放目录", text: Binding(
                    get: { library.directory }, set: { library.select($0) }
                ))
                .textFieldStyle(.roundedBorder)
                .help(library.directory)
                .onSubmit { Task { await library.inspect() } }
                Button {
                    let picker = NSOpenPanel()
                    picker.canChooseFiles = false
                    picker.canChooseDirectories = true
                    picker.canCreateDirectories = true
                    picker.allowsMultipleSelection = false
                    if picker.runModal() == .OK, let url = picker.url { library.select(url.path) }
                } label: {
                    Image(systemName: "folder")
                }
                .help("选择本地目录")
            }
            .disabled(host.running || host.operation != nil || library.downloading)
            if library.downloading || !library.ready {
                Text(library.message).font(.caption).foregroundStyle(.secondary).lineLimit(3)
            } else if let notice = library.notice(for: host.profile) {
                Text(notice).font(.caption).foregroundStyle(.orange)
                if library.message != "主干可用" {
                    Text(library.message).font(.caption).foregroundStyle(.secondary).lineLimit(3)
                }
            } else {
                Text(host.running ? "停止服务后可更改目录" : library.message)
                    .foregroundStyle(.secondary).font(.caption)
            }
        }
    }

    private func setLoginItem(_ enabled: Bool) {
        let item = SMAppService.mainApp
        loginError = nil
        defer { loginStatus = item.status }
        do {
            if enabled {
                if item.status == .requiresApproval {
                    SMAppService.openSystemSettingsLoginItems()
                } else if item.status != .enabled {
                    try item.register()
                }
            } else if item.status == .enabled {
                try item.unregister()
            }
        } catch {
            loginError = "无法更改登录项。" + error.localizedDescription
        }
    }

    private func profileButton(_ mode: Profile) -> some View {
        let selected = (host.pending ?? host.profile) == mode
        return Button {
            run(.change(mode))
        } label: {
            HStack(spacing: 6) {
                Image(systemName: mode == .performance ? "speedometer" : "memorychip")
                Text(mode.title).fontWeight(.medium)
                Spacer()
                if selected {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(accent)
                }
            }
            .padding(.horizontal, 12)
            .frame(maxWidth: .infinity, minHeight: 36)
            .background(selected ? accent.opacity(0.14) : Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(selected ? accent : .clear, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .help("空闲时切换，已装载的模型会自动重新装载")
    }

    private func run(_ action: ModelHost.Action) {
        Task { await host.perform(action) }
    }
}
