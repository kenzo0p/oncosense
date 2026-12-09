import { BrandLockup } from "@/components/brand"
import { DisclaimerBanner, ServingNotice } from "@/components/shell/banners"

/** The sign-in screens: no sidebar, the notices still shown. */
export default function AuthLayout({ children }: LayoutProps<"/">) {
  return (
    <div className="min-h-svh bg-background">
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-4 py-6 md:py-10">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <BrandLockup />
        </div>
        <div className="grid gap-2 lg:grid-cols-[auto_minmax(0,1fr)]">
          <DisclaimerBanner />
          <ServingNotice />
        </div>
        {children}
      </div>
    </div>
  )
}
