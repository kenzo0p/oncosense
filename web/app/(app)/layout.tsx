import { AppShell } from "@/components/shell/app-shell"

/** Every page of the application: sidebar, header and the notices. */
export default function AppLayout({ children }: LayoutProps<"/">) {
  return <AppShell>{children}</AppShell>
}
