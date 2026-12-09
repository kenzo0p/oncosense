import type { Metadata } from "next"
import { Inter, JetBrains_Mono } from "next/font/google"

import { Providers } from "@/components/providers"

import "./globals.css"

const inter = Inter({ variable: "--font-sans", subsets: ["latin"] })
const mono = JetBrains_Mono({ variable: "--font-mono-code", subsets: ["latin"] })

export const metadata: Metadata = {
  title: { default: "OncoSense", template: "%s · OncoSense" },
  description:
    "Research decision-support prototype for lung cancer risk (clinical, CT and fusion models). Not for clinical use.",
  robots: { index: false, follow: false },
}

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${inter.variable} ${mono.variable} h-full antialiased`}
    >
      <body className="min-h-svh">
        <Providers>{children}</Providers>
      </body>
    </html>
  )
}
