export default function ImagePreview({ title, src, actions }) {
  return (
    <div className="bg-white rounded-lg shadow border p-4">
      <div className="flex items-center justify-between mb-2">
        <h3 className="font-medium">{title}</h3>
        <div className="space-x-2">{actions}</div>
      </div>
      <div className="w-full overflow-auto rounded bg-slate-50 flex items-center justify-center min-h-[150px]">
        {src ? (
          <img src={src} alt={title} className="max-w-full max-h-[70vh] object-contain" />
        ) : (
          <div className="text-slate-400 py-12">No image</div>
        )}
      </div>
    </div>
  )
}
